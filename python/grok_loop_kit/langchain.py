"""
LangChain / LangGraph chat-model adapter for grok-loop-kit.

Mirrors the TypeScript ``GrokLoopChatModel`` in ``src/langgraph.ts``: subclasses
``BaseChatModel``, converts LangChain messages and tool definitions to xAI
Responses API format, compacts incoming history on schedule or over token
budget, and attaches ``_grokLoopKit`` bookkeeping and ``usage_metadata`` on the
returned ``AIMessage``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langchain_core.utils.function_calling import convert_to_openai_tool
except ImportError as exc:
    raise ImportError(
        "GrokLoopChatModel requires langchain-core>=0.3. "
        "Install it with: pip install grok-loop-kit[langchain]"
    ) from exc

if hasattr(BaseChatModel, "model_fields"):
    from pydantic import Field, PrivateAttr
else:  # Minimal BaseChatModel stub fallback for dependency-free unit tests.

    def Field(default: Any = None, **_: Any) -> Any:  # type: ignore[no-redef]
        return default

    def PrivateAttr(default: Any = None, **_: Any) -> Any:  # type: ignore[no-redef]
        return default


from .async_client import AsyncGrokLoopClient
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_COMPACT_AT_TOKENS,
    DEFAULT_COMPACT_EVERY,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MODEL,
    DEFAULT_RETRY_BASE_MS,
    CompactionEvent,
    GrokLoopClient,
    GrokLoopKitMeta,
    InputItem,
    Poster,
    ReasoningEffort,
    StreamEventAccumulator,
    Tool,
    build_compacted_transcript,
    extract_assistant_text,
    validate_reasoning_effort,
)
from .policy import (
    DEFAULT_CLIFF_TOKENS,
    DEFAULT_COMPACTION_OUTPUT_COST_MULTIPLIER,
    DEFAULT_COST_POLICY,
    DEFAULT_EXPECTED_REMAINING_TURNS,
    DEFAULT_INITIAL_COMPACTION_RATIO,
    DEFAULT_MAX_PINNED_INVARIANT_CHARS,
    DEFAULT_MAX_PINNED_INVARIANTS,
    DEFAULT_MIN_COMPACTED_TOKENS,
    DEFAULT_RECALL_CHECK_MODE,
    CompactionReason,
    CompactionSkipEvent,
    CostPolicy,
    RecallCheckContext,
    RecallCheckMode,
    RecallWarningEvent,
    ResolvedPolicyConfig,
    apply_compaction_outcome,
    check_post_compaction_reply_recall,
    ensure_pinned_ledger,
    estimate_input_tokens,
    evaluate_post_turn_compaction,
    evaluate_preflight_compaction,
    is_pinned_ledger_item,
    resolve_policy_config,
    split_preflight_compaction,
)

MAX_PREFIX_CACHE_ENTRIES = 8
_STREAM_DONE = object()


def _hash_items(items: Sequence[InputItem]) -> str:
    canonical = json.dumps(list(items), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _strip_ledger(items: Sequence[InputItem]) -> List[InputItem]:
    return [item for item in items if not is_pinned_ledger_item(item)]

if TYPE_CHECKING:
    from langchain_core.callbacks import (
        AsyncCallbackManagerForLLMRun,
        CallbackManagerForLLMRun,
    )
    from langchain_core.language_models.base import LanguageModelInput
    from langchain_core.runnables import Runnable
    from langchain_core.tools import BaseTool


def _resolve_api_key(api_key: Any) -> str:
    if api_key is not None:
        raw = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else str(api_key)
        if raw:
            return raw
    return (
        os.environ.get("XAI_API_KEY")
        or os.environ.get("GROK_API_KEY")
        or "grok-loop-kit-placeholder"
    )


def _message_to_text(msg: BaseMessage) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    if isinstance(content, Mapping):
        return json.dumps(dict(content))
    return "" if content is None else str(content)


def _message_to_input(msg: BaseMessage) -> List[InputItem]:
    msg_type = getattr(msg, "type", "")
    if msg_type == "system":
        return [{"role": "system", "content": _message_to_text(msg)}]
    if msg_type == "tool":
        return [
            {
                "type": "function_call_output",
                "call_id": getattr(msg, "tool_call_id", ""),
                "output": _message_to_text(msg),
            }
        ]
    if msg_type == "ai":
        items: List[InputItem] = []
        additional = getattr(msg, "additional_kwargs", None)
        if isinstance(additional, Mapping):
            raw_reasoning = additional.get("_grokReasoning")
            if isinstance(raw_reasoning, list):
                for r in raw_reasoning:
                    if isinstance(r, Mapping):
                        items.append(dict(r))
        text = _message_to_text(msg)
        if text:
            items.append({"role": "assistant", "content": text})
        for tc in getattr(msg, "tool_calls", None) or []:
            if isinstance(tc, Mapping):
                call_id = tc.get("id") or ""
                name = tc.get("name") or ""
                args = tc.get("args")
            else:
                call_id = getattr(tc, "id", None) or ""
                name = getattr(tc, "name", None) or ""
                args = getattr(tc, "args", None)
            items.append(
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(args if args is not None else {}),
                }
            )
        return items if items else [{"role": "assistant", "content": ""}]
    return [{"role": "user", "content": _message_to_text(msg)}]


def _flatten_openai_tool(tool: Mapping[str, Any]) -> Tool:
    fn = tool.get("function")
    if isinstance(fn, Mapping):
        out: Tool = {"type": "function", "name": fn.get("name")}
        for key in ("description", "parameters", "strict"):
            if fn.get(key) is not None:
                out[key] = fn[key]
        return out
    return dict(tool)


def _to_xai_tool(tool: Any) -> Tool:
    if isinstance(tool, Mapping):
        if "function" in tool:
            return _flatten_openai_tool(tool)
        if tool.get("type") == "function" and "name" in tool:
            return dict(tool)
        if "name" in tool:
            return {"type": "function", **{k: v for k, v in tool.items() if v is not None}}
    converted = convert_to_openai_tool(tool)
    return _flatten_openai_tool(converted)


def _maybe_xai_tool(tool: Any) -> Tool:
    if isinstance(tool, Mapping) and "function" not in tool and tool.get("type") == "function":
        return dict(tool)
    return _to_xai_tool(tool)


def _safe_json(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    except json.JSONDecodeError:
        return {}


class GrokLoopChatModel(BaseChatModel):
    """
    LangChain ``BaseChatModel`` backed by ``GrokLoopClient`` with automatic
    Grok 4.7 context compaction and tool-call normalization.
    """

    api_key: Optional[Any] = Field(default=None, exclude=True)
    model: str = DEFAULT_MODEL
    compact_every: int = DEFAULT_COMPACT_EVERY
    compact_at_tokens: int = DEFAULT_COMPACT_AT_TOKENS
    cost_policy: CostPolicy = DEFAULT_COST_POLICY
    cliff_tokens: int = DEFAULT_CLIFF_TOKENS
    cliff_margin_tokens: Optional[int] = None
    expected_remaining_turns: int = DEFAULT_EXPECTED_REMAINING_TURNS
    expected_total_turns: Optional[int] = None
    compaction_output_cost_multiplier: float = DEFAULT_COMPACTION_OUTPUT_COST_MULTIPLIER
    min_compacted_tokens: int = DEFAULT_MIN_COMPACTED_TOKENS
    on_compaction_skip: Optional[Callable[[CompactionSkipEvent], None]] = Field(
        default=None, exclude=True
    )
    pinned_invariants: Optional[List[str]] = None
    max_pinned_invariants: int = DEFAULT_MAX_PINNED_INVARIANTS
    max_pinned_invariant_chars: int = DEFAULT_MAX_PINNED_INVARIANT_CHARS
    recall_check_mode: RecallCheckMode = DEFAULT_RECALL_CHECK_MODE
    recall_verifier: Optional[Callable[[RecallCheckContext], List[str]]] = Field(
        default=None, exclude=True
    )
    on_recall_warning: Optional[Callable[[RecallWarningEvent], None]] = Field(
        default=None, exclude=True
    )
    base_url: str = DEFAULT_BASE_URL
    reasoning_effort: Optional[ReasoningEffort] = None
    instructions: Optional[str] = None
    headers: Optional[Dict[str, str]] = None
    timeout: Optional[float] = None
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_base_ms: int = DEFAULT_RETRY_BASE_MS
    on_compact: Optional[Callable[[CompactionEvent], None]] = Field(default=None, exclude=True)
    extra_body: Optional[Dict[str, Any]] = None
    poster: Optional[Poster] = Field(default=None, exclude=True)
    stream_poster: Optional[Callable[..., Any]] = Field(default=None, exclude=True)

    total_compactions: int = Field(default=0, exclude=True)
    skipped_compactions: int = Field(default=0, exclude=True)
    estimated_tokens_saved: int = Field(default=0, exclude=True)
    last_meta: Optional[GrokLoopKitMeta] = Field(default=None, exclude=True)

    _gen_count: int = PrivateAttr(default=0)
    _turns_since_compact: int = PrivateAttr(default=0)
    _observed_compaction_ratio: float = PrivateAttr(default=DEFAULT_INITIAL_COMPACTION_RATIO)
    _policy: Optional[ResolvedPolicyConfig] = PrivateAttr(default=None)
    _engine: Optional[GrokLoopClient] = PrivateAttr(default=None)
    _async_engine: Optional[AsyncGrokLoopClient] = PrivateAttr(default=None)
    _prefix_cache: List[Tuple[int, str, List[InputItem]]] = PrivateAttr(default_factory=list)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if getattr(self, "_engine", None) is None:
            self._init_engines()

    def model_post_init(self, __context: Any) -> None:
        self._init_engines()

    def _init_engines(self) -> None:
        self._policy = resolve_policy_config(
            cost_policy=self.cost_policy,
            cliff_tokens=self.cliff_tokens,
            cliff_margin_tokens=self.cliff_margin_tokens,
            expected_remaining_turns=self.expected_remaining_turns,
            expected_total_turns=self.expected_total_turns,
            compaction_output_cost_multiplier=self.compaction_output_cost_multiplier,
            min_compacted_tokens=self.min_compacted_tokens,
            pinned_invariants=self.pinned_invariants,
            max_pinned_invariants=self.max_pinned_invariants,
            max_pinned_invariant_chars=self.max_pinned_invariant_chars,
            recall_check_mode=self.recall_check_mode,
        )
        resolved_key = _resolve_api_key(self.api_key)
        sync_client = GrokLoopClient(
            resolved_key,
            compact_every=self.compact_every,
            compact_at_tokens=self.compact_at_tokens,
            cost_policy=self.cost_policy,
            cliff_tokens=self.cliff_tokens,
            cliff_margin_tokens=self.cliff_margin_tokens,
            expected_remaining_turns=self.expected_remaining_turns,
            expected_total_turns=self.expected_total_turns,
            compaction_output_cost_multiplier=self.compaction_output_cost_multiplier,
            min_compacted_tokens=self.min_compacted_tokens,
            on_compaction_skip=self.on_compaction_skip,
            pinned_invariants=self.pinned_invariants,
            max_pinned_invariants=self.max_pinned_invariants,
            max_pinned_invariant_chars=self.max_pinned_invariant_chars,
            recall_check_mode=self.recall_check_mode,
            recall_verifier=self.recall_verifier,
            on_recall_warning=self.on_recall_warning,
            model=self.model,
            base_url=self.base_url,
            instructions=self.instructions,
            headers=self.headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
            retry_base_ms=self.retry_base_ms,
            on_compact=self.on_compact,
            extra_body=self.extra_body,
            reasoning_effort=self.reasoning_effort,
            poster=self.poster,
            stream_poster=self.stream_poster,
        )
        self._engine = sync_client
        self._async_engine = AsyncGrokLoopClient(resolved_key, _client=sync_client)

    @property
    def engine(self) -> GrokLoopClient:
        if self._engine is None:
            self._init_engines()
        assert self._engine is not None
        return self._engine

    @property
    def _resolved_policy(self) -> ResolvedPolicyConfig:
        if self._policy is None:
            self._init_engines()
        assert self._policy is not None
        return self._policy

    @property
    def _llm_type(self) -> str:
        return "grok-loop-kit"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "compact_every": self.compact_every,
            "compact_at_tokens": self.compact_at_tokens,
            "cost_policy": self.cost_policy,
            "reasoning_effort": self.reasoning_effort,
        }

    @property
    def lc_secrets(self) -> Dict[str, str]:
        return {"api_key": "XAI_API_KEY"}

    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], type, Callable[..., Any], BaseTool]],
        *,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools normalized to xAI's flat function-tool shape."""
        formatted = [_to_xai_tool(t) for t in tools]
        bind_kwargs: Dict[str, Any] = dict(kwargs)
        if tool_choice is not None:
            bind_kwargs["tool_choice"] = tool_choice
        return self.bind(tools=formatted, **bind_kwargs)

    def _lookup_prefix_cache(
        self, base_input: Sequence[InputItem]
    ) -> Optional[Tuple[int, str, List[InputItem]]]:
        for entry in reversed(getattr(self, "_prefix_cache", None) or []):
            prefix_len, prefix_hash, _ = entry
            if len(base_input) >= prefix_len and _hash_items(base_input[:prefix_len]) == prefix_hash:
                return entry
        return None

    def _record_prefix_cache(
        self, raw_prefix: Sequence[InputItem], compacted_items: Sequence[InputItem]
    ) -> None:
        if not raw_prefix or not compacted_items:
            return
        prefix_hash = _hash_items(raw_prefix)
        cache = [e for e in (getattr(self, "_prefix_cache", None) or []) if e[1] != prefix_hash]
        cache.append((len(raw_prefix), prefix_hash, list(compacted_items)))
        if len(cache) > MAX_PREFIX_CACHE_ENTRIES:
            cache = cache[-MAX_PREFIX_CACHE_ENTRIES:]
        self._prefix_cache = cache

    def _map_head_to_raw_prefix(
        self,
        to_compact: Sequence[InputItem],
        raw_base: List[InputItem],
        active_cache: Optional[Tuple[int, str, List[InputItem]]],
        has_invariants: bool,
    ) -> Optional[List[InputItem]]:
        compact_base = _strip_ledger(to_compact) if has_invariants else list(to_compact)
        if active_cache is None:
            return compact_base if compact_base else None
        prefix_len, _, compacted_items = active_cache
        if len(compact_base) < len(compacted_items):
            return None
        end = prefix_len + (len(compact_base) - len(compacted_items))
        return raw_base[:end] if end <= len(raw_base) else None

    def _prepare_turn(
        self, messages: List[BaseMessage], kwargs: Dict[str, Any]
    ) -> Tuple[
        List[InputItem],
        Optional[Tuple[List[InputItem], List[InputItem], CompactionReason, Optional[int], bool]],
        Optional[List[Tool]],
        Optional[ReasoningEffort],
        Optional[Dict[str, Any]],
        List[InputItem],
        Optional[Tuple[int, str, List[InputItem]]],
    ]:
        reasoning = kwargs.get("reasoning")
        effort = kwargs.get("reasoning_effort")
        if effort is None and isinstance(reasoning, Mapping):
            effort = reasoning.get("effort")
        validated_effort = validate_reasoning_effort(effort, self.engine.model)

        self._gen_count += 1
        self._turns_since_compact += 1
        policy = self._resolved_policy
        raw_tools = kwargs.get("tools")
        tools = [_maybe_xai_tool(t) for t in raw_tools] if raw_tools else None

        raw_base = [item for msg in messages for item in _message_to_input(msg)]
        active_cache = self._lookup_prefix_cache(raw_base)
        effective_base = (
            [*active_cache[2], *raw_base[active_cache[0]:]]
            if active_cache is not None
            else raw_base
        )
        input_items = (
            ensure_pinned_ledger(effective_base, policy.pinned_invariants)
            if policy.pinned_invariants
            else effective_base
        )

        compact_plan: Optional[
            Tuple[List[InputItem], List[InputItem], CompactionReason, Optional[int], bool]
        ] = None

        if policy.cost_policy == "cliff-aware":
            pre = evaluate_preflight_compaction(
                policy=policy,
                messages=input_items,
                pending_count=1,
                accumulated_tokens=0,
                observed_compaction_ratio=self._observed_compaction_ratio,
                instructions=self.instructions,
                tools=tools,
            )
            if pre.should_compact:
                if pre.mode == "head":
                    compact_plan = (
                        pre.head,
                        pre.tail,
                        "cliff-preflight",
                        pre.projected_input_tokens,
                        True,
                    )
                else:
                    compact_plan = (
                        input_items,
                        [],
                        "cliff-preflight",
                        pre.projected_input_tokens,
                        False,
                    )
            elif len(input_items) > 1:
                current_tokens = estimate_input_tokens(input_items, self.instructions, tools)
                decision = evaluate_post_turn_compaction(
                    policy=policy,
                    turn_count=self._gen_count,
                    compact_every=self.compact_every,
                    compact_at_tokens=self.compact_at_tokens,
                    current_tokens=current_tokens,
                    observed_compaction_ratio=self._observed_compaction_ratio,
                )
                if decision.action == "compact":
                    head, tail = split_preflight_compaction(input_items, 1)
                    if head:
                        compact_plan = (head, tail, decision.reason or "schedule", None, False)
                elif decision.action == "skip" and decision.skip_reason is not None:
                    self.skipped_compactions += 1
                    if self.on_compaction_skip:
                        self.on_compaction_skip(
                            CompactionSkipEvent(
                                atTurn=self._gen_count,
                                currentTokens=current_tokens,
                                projectedRemainingSavings=decision.projected_remaining_savings,
                                compactionCost=decision.compaction_cost,
                                remainingTurns=decision.remaining_turns,
                                reason=decision.skip_reason,
                            )
                        )
        else:
            over_budget = estimate_input_tokens(input_items) > self.compact_at_tokens
            on_schedule = self._gen_count % self.compact_every == 0
            if len(input_items) > 1 and (on_schedule or over_budget):
                head, tail = split_preflight_compaction(input_items, 1)
                if head:
                    reason: CompactionReason = (
                        "budget" if (over_budget and not on_schedule) else "schedule"
                    )
                    compact_plan = (head, tail, reason, None, False)

        extra_body: Dict[str, Any] = dict(kwargs.get("extra_body") or {})
        if kwargs.get("tool_choice") is not None:
            extra_body["tool_choice"] = kwargs["tool_choice"]

        return (
            input_items,
            compact_plan,
            tools,
            validated_effort,
            (extra_body or None),
            raw_base,
            active_cache,
        )

    def _apply_compaction(
        self,
        compaction: Dict[str, Any],
        to_compact: List[InputItem],
        tail: List[InputItem],
        reason: CompactionReason = "schedule",
        projected_input_tokens: Optional[int] = None,
        cache_raw_prefix: Optional[Sequence[InputItem]] = None,
    ) -> Tuple[List[InputItem], List[InputItem]]:
        policy = self._resolved_policy
        next_compactions = self.total_compactions + 1
        compacted_items = build_compacted_transcript(compaction)
        outcome = apply_compaction_outcome(
            compaction=compaction,
            to_compact=to_compact,
            tail=tail,
            fallback_pre_tokens=estimate_input_tokens(to_compact),
            observed_compaction_ratio=self._observed_compaction_ratio,
            policy=policy,
            at_turn=self._gen_count,
            total_compactions=next_compactions,
            build_transcript=lambda _c: compacted_items,
        )
        self.estimated_tokens_saved += outcome.tokens_saved
        self._observed_compaction_ratio = outcome.observed_compaction_ratio
        self.total_compactions = next_compactions
        self._turns_since_compact = 0
        if cache_raw_prefix:
            self._record_prefix_cache(cache_raw_prefix, compacted_items)
        if outcome.recall_warning and self.on_recall_warning:
            self.on_recall_warning(outcome.recall_warning)

        if self.on_compact:
            self.on_compact(
                CompactionEvent(
                    totalCompactions=self.total_compactions,
                    estimatedTokensSaved=self.estimated_tokens_saved,
                    droppedMessageCount=outcome.dropped_message_count,
                    atTurn=self._gen_count,
                    compaction=compaction,
                    reason=reason,
                    projectedInputTokens=projected_input_tokens,
                )
            )
        return outcome.messages, compacted_items

    def _preflight_fallback_tokens(
        self,
        check_fallback: bool,
        input_items: List[InputItem],
        tools: Optional[List[Tool]],
    ) -> Optional[int]:
        if not check_fallback:
            return None
        projected = estimate_input_tokens(input_items, self.instructions, tools)
        return projected if projected >= self._resolved_policy.cliff_threshold else None

    def _prepare_request(
        self, messages: List[BaseMessage], kwargs: Dict[str, Any]
    ) -> Tuple[
        List[InputItem],
        Optional[List[Tool]],
        Optional[ReasoningEffort],
        Optional[Dict[str, Any]],
        bool,
    ]:
        (
            input_items,
            compact_plan,
            tools,
            effort,
            extra_body,
            raw_base,
            active_cache,
        ) = self._prepare_turn(messages, kwargs)
        has_invariants = bool(self._resolved_policy.pinned_invariants)

        if compact_plan is not None:
            to_compact, tail, reason, projected, check_fallback = compact_plan
            raw_prefix = self._map_head_to_raw_prefix(
                to_compact, raw_base, active_cache, has_invariants
            )
            compaction = self.engine.compact_input(to_compact)
            input_items, compacted_items = self._apply_compaction(
                compaction, to_compact, tail, reason, projected, cache_raw_prefix=raw_prefix
            )
            if raw_prefix:
                active_cache = (len(raw_prefix), _hash_items(raw_prefix), compacted_items)
            fallback_tok = self._preflight_fallback_tokens(check_fallback, input_items, tools)
            if fallback_tok is not None:
                fallback_prefix = self._map_head_to_raw_prefix(
                    input_items, raw_base, active_cache, has_invariants
                )
                compaction = self.engine.compact_input(input_items)
                input_items, _ = self._apply_compaction(
                    compaction,
                    input_items,
                    [],
                    "cliff-preflight",
                    fallback_tok,
                    cache_raw_prefix=fallback_prefix,
                )

        return input_items, tools, effort, extra_body, compact_plan is not None

    def _finalize_completion(
        self, completion: Dict[str, Any], *, compacted_this_turn: bool = False
    ) -> Dict[str, Any]:
        text = extract_assistant_text(completion)
        policy = self._resolved_policy
        if compacted_this_turn and policy.pinned_invariants:
            warning = check_post_compaction_reply_recall(
                reply_text=text,
                completion=completion,
                invariants=policy.pinned_invariants,
                mode=policy.recall_check_mode,
                verifier=self.recall_verifier,
                at_turn=self._gen_count,
                total_compactions=self.total_compactions,
            )
            if warning and self.on_recall_warning:
                self.on_recall_warning(warning)

        reasoning_items = [
            dict(item)
            for item in (completion.get("output") or [])
            if isinstance(item, Mapping) and item.get("type") == "reasoning"
        ]
        tool_calls = [
            {
                "id": c.get("call_id") or c.get("id") or "",
                "name": c.get("name") or "",
                "args": _safe_json(c.get("arguments")),
                "type": "tool_call",
            }
            for c in self.engine.get_tool_calls(completion)
        ]

        meta = GrokLoopKitMeta(
            turnsSinceCompact=self._turns_since_compact,
            estimatedTokensSaved=self.estimated_tokens_saved,
            totalCompactions=self.total_compactions,
        )
        self.last_meta = meta
        meta_dict = meta.as_dict()

        usage = completion.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        raw_total = usage.get("total_tokens")
        tot_tok = (
            int(raw_total)
            if isinstance(raw_total, (int, float)) and not isinstance(raw_total, bool)
            else (in_tok + out_tok)
        )

        return {
            "text": text,
            "tool_calls": tool_calls,
            "reasoning_items": reasoning_items,
            "meta_dict": meta_dict,
            "usage": usage,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "tot_tok": tot_tok,
        }

    def _build_chat_result(
        self, completion: Dict[str, Any], *, compacted_this_turn: bool = False
    ) -> ChatResult:
        out = self._finalize_completion(completion, compacted_this_turn=compacted_this_turn)
        ai_kwargs: Dict[str, Any] = {
            "content": out["text"],
            "tool_calls": out["tool_calls"],
            "response_metadata": {"_grokLoopKit": out["meta_dict"], "usage": out["usage"]},
            "usage_metadata": {
                "input_tokens": out["in_tok"],
                "output_tokens": out["out_tok"],
                "total_tokens": out["tot_tok"],
            },
        }
        if out["reasoning_items"]:
            ai_kwargs["additional_kwargs"] = {"_grokReasoning": out["reasoning_items"]}

        message = AIMessage(**ai_kwargs)
        usage = out["usage"]
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={
                "token_usage": {
                    "prompt_tokens": usage.get("input_tokens"),
                    "completion_tokens": usage.get("output_tokens"),
                    "total_tokens": usage.get("total_tokens", out["tot_tok"]),
                },
                "model_name": completion.get("model") or self.model,
                "_grokLoopKit": out["meta_dict"],
            },
        )

    def _build_final_chunk(
        self, completion: Dict[str, Any], *, compacted_this_turn: bool = False
    ) -> ChatGenerationChunk:
        out = self._finalize_completion(completion, compacted_this_turn=compacted_this_turn)
        chunk_kwargs: Dict[str, Any] = {
            "content": "",
            "tool_calls": out["tool_calls"],
            "response_metadata": {"_grokLoopKit": out["meta_dict"], "usage": out["usage"]},
            "usage_metadata": {
                "input_tokens": out["in_tok"],
                "output_tokens": out["out_tok"],
                "total_tokens": out["tot_tok"],
            },
        }
        if out["reasoning_items"]:
            chunk_kwargs["additional_kwargs"] = {"_grokReasoning": out["reasoning_items"]}
        return ChatGenerationChunk(message=AIMessageChunk(**chunk_kwargs))

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager  # Reasoning models on xAI Responses API reject/ignore stop sequences.
        input_items, tools, effort, extra_body, compacted = self._prepare_request(messages, kwargs)
        completion = self.engine.create_response(
            input_items, tools=tools, reasoning_effort=effort, extra_body=extra_body
        )
        return self._build_chat_result(completion, compacted_this_turn=compacted)

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        del run_manager
        return await asyncio.to_thread(self._generate, messages, stop, None, **kwargs)

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del stop
        input_items, tools, effort, extra_body, compacted = self._prepare_request(messages, kwargs)
        acc = StreamEventAccumulator(self.engine.model)
        for ev in self.engine.stream_events(
            input_items, tools=tools, reasoning_effort=effort, extra_body=extra_body
        ):
            delta = acc.handle(ev)
            if delta is not None:
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=delta))
                yield chunk
                if run_manager and hasattr(run_manager, "on_llm_new_token"):
                    run_manager.on_llm_new_token(delta)
        yield self._build_final_chunk(acc.to_completion(), compacted_this_turn=compacted)

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del stop
        input_items, tools, effort, extra_body, compacted = await asyncio.to_thread(
            self._prepare_request, messages, kwargs
        )
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def _put(kind: str, payload: Any) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

        def _worker() -> None:
            try:
                for ev in self.engine.stream_events(
                    input_items, tools=tools, reasoning_effort=effort, extra_body=extra_body
                ):
                    _put("ev", ev)
            except Exception as exc:
                _put("err", exc)
            finally:
                _put("done", _STREAM_DONE)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        acc = StreamEventAccumulator(self.engine.model)
        while True:
            kind, payload = await queue.get()
            if kind == "err":
                raise payload
            if kind == "done":
                break
            delta = acc.handle(payload)
            if delta is not None:
                yield ChatGenerationChunk(message=AIMessageChunk(content=delta))
                if run_manager and hasattr(run_manager, "on_llm_new_token"):
                    await run_manager.on_llm_new_token(delta)
        yield self._build_final_chunk(acc.to_completion(), compacted_this_turn=compacted)
