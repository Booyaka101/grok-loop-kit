"""
GrokLoopClient — a thin wrapper over xAI's Responses API that transparently
applies Grok 4.7 context compaction inside an agent loop.

Mirrors the TypeScript implementation. Uses only the standard library
(urllib) so it has no runtime dependencies.

Docs:
  https://docs.x.ai/docs/models
  https://docs.x.ai/developers/model-capabilities/text/reasoning
  https://docs.x.ai/developers/advanced-api-usage/context-compaction
"""

from __future__ import annotations

import codecs
import email.utils
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Mapping, Optional, Sequence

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
    normalize_pinned_invariants,
    resolve_policy_config,
    run_preflight_cliff_guard,
)

InputItem = Dict[str, Any]
Tool = Dict[str, Any]
ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh"]

BASE_REASONING_EFFORTS = frozenset({"low", "medium", "high", "xhigh"})
PROTECTED_BODY_KEYS = frozenset({"input", "stream"})

DEFAULT_COMPACT_EVERY = 8
DEFAULT_COMPACT_AT_TOKENS = 8000
DEFAULT_MODEL = "grok-4.7"
DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BASE_MS = 500
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _is_grok_47_model(model: str) -> bool:
    normalized = model.strip().lower()
    return normalized == "grok-4.7" or normalized.startswith("grok-4.7-")


def validate_reasoning_effort(
    effort: Optional[str], model: str = DEFAULT_MODEL
) -> Optional[ReasoningEffort]:
    """Validate optional reasoning effort against the target model's supported values."""
    if effort is None:
        return None
    allow_none = not _is_grok_47_model(model)
    valid = isinstance(effort, str) and (
        effort in BASE_REASONING_EFFORTS or (allow_none and effort == "none")
    )
    if not valid:
        expected = "none, low, medium, high, xhigh" if allow_none else "low, medium, high, xhigh"
        raise ValueError(
            f"grok-loop-kit: invalid reasoning_effort {effort!r} for model {model!r}; "
            f"expected one of {expected}"
        )
    return effort  # type: ignore[return-value]


def _normalize_sse_chunk(raw: str, *, flush: bool) -> str:
    with_crlf = raw.replace("\r\n", "\n")
    if flush:
        return with_crlf.replace("\r", "\n")
    if with_crlf.endswith("\r"):
        return with_crlf[:-1].replace("\r", "\n") + "\r"
    return with_crlf.replace("\r", "\n")


def _extract_sse_block_data(block: str) -> Optional[str]:
    data_lines: List[str] = []
    for line in block.split("\n"):
        if line.startswith("data:"):
            raw = line[5:]
            data_lines.append(raw[1:] if raw.startswith(" ") else raw)
    if not data_lines:
        return None
    payload = "\n".join(data_lines).strip()
    if not payload or payload == "[DONE]":
        return None
    return payload


def _parse_sse_block(block: str) -> Optional[Dict[str, Any]]:
    payload = _extract_sse_block_data(block)
    if not payload:
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def iter_sse_events(chunks: Iterable[bytes]) -> Iterator[Dict[str, Any]]:
    """Decode raw SSE byte chunks (UTF-8 replace, CRLF-safe, EOF flush) into event dicts."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    for raw in chunks:
        buf = _normalize_sse_chunk(buf + decoder.decode(raw, final=False), flush=False)
        blocks = buf.split("\n\n")
        buf = blocks.pop()
        for block in blocks:
            ev = _parse_sse_block(block)
            if ev is not None:
                yield ev
    buf = _normalize_sse_chunk(buf + decoder.decode(b"", final=True), flush=True)
    for block in buf.split("\n\n"):
        ev = _parse_sse_block(block)
        if ev is not None:
            yield ev


def _format_stream_error(label: str, ev: Mapping[str, Any]) -> str:
    response = ev.get("response") if isinstance(ev.get("response"), Mapping) else None
    err_obj = ev.get("error") if ev.get("error") is not None else (response.get("error") if response else None)
    incomplete = response.get("incomplete_details") if response and isinstance(response.get("incomplete_details"), Mapping) else None
    parts: List[str] = []
    if isinstance(err_obj, str) and err_obj:
        parts.append(err_obj)
    elif isinstance(err_obj, Mapping):
        if isinstance(err_obj.get("code"), str) and err_obj["code"]:
            parts.append(err_obj["code"])
        if isinstance(err_obj.get("message"), str) and err_obj["message"]:
            parts.append(err_obj["message"])
    msg = ev.get("message")
    if isinstance(msg, str) and msg and msg not in parts:
        parts.append(msg)
    if incomplete and isinstance(incomplete.get("reason"), str) and incomplete["reason"]:
        parts.append(f"reason={incomplete['reason']}")
    detail = f": {' - '.join(parts)}" if parts else ""
    return f"grok-loop-kit: SSE stream {label}{detail}"


class StreamEventAccumulator:
    """Stateful SSE event reducer shared by GrokLoopClient and GrokLoopChatModel."""

    def __init__(self, model: str) -> None:
        self._model = model
        self._text_parts: List[str] = []
        self._items_by_key: Dict[str, Dict[str, Any]] = {}
        self._item_order: List[str] = []
        self._final: Optional[Dict[str, Any]] = None

    def handle(self, ev: Mapping[str, Any]) -> Optional[str]:
        t = ev.get("type") if isinstance(ev.get("type"), str) else ""
        if t.endswith("output_text.delta") and isinstance(ev.get("delta"), str):
            self._text_parts.append(ev["delta"])
            return ev["delta"]
        if t == "response.completed" and ev.get("response"):
            self._final = dict(ev["response"])
            return None
        if t in ("response.failed", "response.incomplete", "error"):
            raise RuntimeError(_format_stream_error(t, ev))
        if t in ("response.output_item.added", "response.output_item.done"):
            item = ev.get("item")
            if isinstance(item, Mapping) and item.get("type") in ("function_call", "reasoning"):
                key = self._item_key(ev, item)
                if key not in self._items_by_key:
                    self._item_order.append(key)
                self._items_by_key[key] = dict(item)
            return None
        if t == "response.function_call_arguments.delta" and isinstance(ev.get("delta"), str):
            key = self._item_key(ev)
            existing = self._items_by_key.get(key)
            if existing and existing.get("type") == "function_call":
                prev = existing.get("arguments") if isinstance(existing.get("arguments"), str) else ""
                existing["arguments"] = prev + ev["delta"]
        return None

    def to_completion(self) -> Dict[str, Any]:
        if self._final is not None:
            return self._final
        output: List[Dict[str, Any]] = [self._items_by_key[k] for k in self._item_order]
        if self._text_parts or not output:
            output.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "".join(self._text_parts)}],
                }
            )
        return {
            "object": "response",
            "status": "completed",
            "model": self._model,
            "output": output,
            "usage": {},
        }

    def _item_key(self, ev: Mapping[str, Any], item: Optional[Mapping[str, Any]] = None) -> str:
        idx = ev.get("output_index")
        if isinstance(idx, int) and not isinstance(idx, bool):
            return f"idx:{idx}"
        ident = (item.get("call_id") or item.get("id")) if item else None
        ident = ident or ev.get("item_id")
        if isinstance(ident, str) and ident:
            return f"id:{ident}"
        return f"seq:{len(self._item_order)}"


@dataclass
class GrokLoopKitMeta:
    """Bookkeeping attached to every completion GrokLoopClient returns."""

    turnsSinceCompact: int
    estimatedTokensSaved: int
    totalCompactions: int

    def as_dict(self) -> Dict[str, int]:
        return {
            "turnsSinceCompact": self.turnsSinceCompact,
            "estimatedTokensSaved": self.estimatedTokensSaved,
            "totalCompactions": self.totalCompactions,
        }


@dataclass
class CompactionEvent:
    """Details passed to the ``on_compact`` hook each time a compaction runs."""

    totalCompactions: int
    estimatedTokensSaved: int
    droppedMessageCount: int
    atTurn: int
    compaction: Dict[str, Any]
    reason: Optional[CompactionReason] = None
    projectedInputTokens: Optional[int] = None


@dataclass
class CompletionWithMeta:
    """A raw Responses API completion plus grok-loop-kit bookkeeping."""

    raw: Dict[str, Any]
    _grokLoopKit: GrokLoopKitMeta

    @property
    def output(self) -> Any:
        return self.raw.get("output")

    @property
    def usage(self) -> Dict[str, Any]:
        return self.raw.get("usage", {})

    def tool_calls(self) -> List[Dict[str, Any]]:
        return [i for i in (self.raw.get("output") or []) if i.get("type") == "function_call"]

    def __getitem__(self, key: str) -> Any:
        if key == "_grokLoopKit":
            return self._grokLoopKit
        return self.raw[key]


# A pluggable HTTP POST returning (parsed_json). Signature:
#   (base_url, path, body, api_key, headers, timeout) -> dict
Poster = Callable[..., Dict[str, Any]]


class _RetryableHTTP(Exception):
    def __init__(self, status: int, retry_after: Optional[str], detail: str):
        super().__init__(detail)
        self.status = status
        self.retry_after = retry_after
        self.detail = detail


def _default_post(base_url, path, body, api_key, headers=None, timeout=None):
    data = json.dumps(body).encode("utf-8")
    hdrs = {"content-type": "application/json", "authorization": f"Bearer {api_key}"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(f"{base_url}{path}", data=data, method="POST", headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        if exc.code in RETRYABLE_STATUS:
            raise _RetryableHTTP(exc.code, exc.headers.get("retry-after"), detail) from exc
        raise RuntimeError(f"grok-loop-kit: POST {path} failed {exc.code}: {detail}") from exc


def _default_stream(base_url, path, body, api_key, headers=None, timeout=None):
    """POST with stream:true and yield parsed SSE event dicts as they arrive."""
    data = json.dumps({**body, "stream": True}).encode("utf-8")
    hdrs = {
        "content-type": "application/json",
        "accept": "text/event-stream",
        "authorization": f"Bearer {api_key}",
    }
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(f"{base_url}{path}", data=data, method="POST", headers=hdrs)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(
            f"grok-loop-kit: POST {path} (stream) failed {exc.code}: {detail}"
        ) from exc
    try:
        yield from iter_sse_events(resp)
    finally:
        resp.close()


class GrokLoopClient:
    """Auto-compacting client for xAI Responses API agent loops."""

    def __init__(
        self,
        api_key: str,
        *,
        compact_every: int = DEFAULT_COMPACT_EVERY,
        compact_at_tokens: int = DEFAULT_COMPACT_AT_TOKENS,
        cost_policy: CostPolicy = DEFAULT_COST_POLICY,
        cliff_tokens: int = DEFAULT_CLIFF_TOKENS,
        cliff_margin_tokens: Optional[int] = None,
        expected_remaining_turns: int = DEFAULT_EXPECTED_REMAINING_TURNS,
        expected_total_turns: Optional[int] = None,
        compaction_output_cost_multiplier: float = DEFAULT_COMPACTION_OUTPUT_COST_MULTIPLIER,
        min_compacted_tokens: int = DEFAULT_MIN_COMPACTED_TOKENS,
        on_compaction_skip: Optional[Callable[[CompactionSkipEvent], None]] = None,
        pinned_invariants: Optional[Sequence[str]] = None,
        max_pinned_invariants: int = DEFAULT_MAX_PINNED_INVARIANTS,
        max_pinned_invariant_chars: int = DEFAULT_MAX_PINNED_INVARIANT_CHARS,
        recall_check_mode: RecallCheckMode = DEFAULT_RECALL_CHECK_MODE,
        recall_verifier: Optional[Callable[[RecallCheckContext], List[str]]] = None,
        on_recall_warning: Optional[Callable[[RecallWarningEvent], None]] = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        instructions: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_base_ms: int = DEFAULT_RETRY_BASE_MS,
        on_compact: Optional[Callable[[CompactionEvent], None]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        reasoning_effort: Optional[ReasoningEffort] = None,
        poster: Optional[Poster] = None,
        stream_poster: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not api_key:
            raise ValueError("grok-loop-kit: api_key is required")
        if compact_every < 1:
            raise ValueError("grok-loop-kit: compact_every must be >= 1")

        self.api_key = api_key
        self.compact_every = compact_every
        self.compact_at_tokens = compact_at_tokens
        self._policy: ResolvedPolicyConfig = resolve_policy_config(
            cost_policy=cost_policy,
            cliff_tokens=cliff_tokens,
            cliff_margin_tokens=cliff_margin_tokens,
            expected_remaining_turns=expected_remaining_turns,
            expected_total_turns=expected_total_turns,
            compaction_output_cost_multiplier=compaction_output_cost_multiplier,
            min_compacted_tokens=min_compacted_tokens,
            pinned_invariants=pinned_invariants,
            max_pinned_invariants=max_pinned_invariants,
            max_pinned_invariant_chars=max_pinned_invariant_chars,
            recall_check_mode=recall_check_mode,
        )
        self.cost_policy: CostPolicy = self._policy.cost_policy
        self.cliff_tokens: int = self._policy.cliff_tokens
        self.cliff_margin_tokens: int = self._policy.cliff_margin_tokens
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.instructions = instructions
        self.headers = headers or {}
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_ms = retry_base_ms
        self.on_compact = on_compact
        self.on_compaction_skip = on_compaction_skip
        self.recall_verifier = recall_verifier
        self.on_recall_warning = on_recall_warning
        self.extra_body = extra_body or {}
        self.reasoning_effort: Optional[ReasoningEffort] = validate_reasoning_effort(
            reasoning_effort, self.model
        )
        self._post_impl: Poster = poster or _default_post
        self._stream_impl = stream_poster or _default_stream

        # State.
        self.messages: List[InputItem] = []
        self.turn_count = 0
        self.accumulated_tokens = 0
        self.turns_since_compact = 0
        self.total_compactions = 0
        self.skipped_compactions = 0
        self.estimated_tokens_saved = 0
        self._last_input_tokens = 0
        self._observed_compaction_ratio = DEFAULT_INITIAL_COMPACTION_RATIO
        self._pending_recall_check = False

    @property
    def pinned_invariants(self) -> List[str]:
        return list(self._policy.pinned_invariants)

    def set_pinned_invariants(self, invariants: Sequence[str]) -> None:
        """Replace pinned invariants, enforcing strict item and character caps."""
        self._policy.pinned_invariants = normalize_pinned_invariants(
            invariants,
            self._policy.max_pinned_invariants,
            self._policy.max_pinned_invariant_chars,
        )
        if self.messages:
            self.messages = ensure_pinned_ledger(self.messages, self._policy.pinned_invariants)

    def send_message(
        self,
        user_content: str,
        tools: Optional[List[Tool]] = None,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> CompletionWithMeta:
        """Send a user turn through the loop, auto-compacting when due."""
        return self._execute_turn(
            [{"role": "user", "content": user_content}],
            1,
            tools,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            execute_request=lambda: self._post_responses(
                self.messages, tools, reasoning_effort=reasoning_effort, extra_body=extra_body
            ),
        )

    def send_tool_outputs(
        self,
        outputs: List[Dict[str, str]],
        tools: Optional[List[Tool]] = None,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> CompletionWithMeta:
        """Submit tool-call results and continue the loop (counts as a turn)."""
        pending = [
            {"type": "function_call_output", "call_id": o["call_id"], "output": o["output"]}
            for o in outputs
        ]
        return self._execute_turn(
            pending,
            len(outputs),
            tools,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            execute_request=lambda: self._post_responses(
                self.messages, tools, reasoning_effort=reasoning_effort, extra_body=extra_body
            ),
        )

    def stream_events(
        self,
        input_items: List[InputItem],
        tools: Optional[List[Tool]] = None,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stateless SSE stream: yield parsed event dicts without mutating transcript state."""
        body = self._build_responses_body(
            input_items,
            tools,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            stream=True,
        )
        yield from self._stream_impl(
            self.base_url, "/responses", body, self.api_key, self.headers, self.timeout
        )

    def stream_message(
        self,
        user_content: str,
        tools: Optional[List[Tool]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> CompletionWithMeta:
        """Stream a user turn: deltas go to ``on_token``; returns the final completion."""

        def _do_stream() -> Dict[str, Any]:
            acc = StreamEventAccumulator(self.model)
            for ev in self.stream_events(
                self.messages, tools, reasoning_effort=reasoning_effort, extra_body=extra_body
            ):
                delta = acc.handle(ev)
                if delta is not None and on_token:
                    on_token(delta)
            return acc.to_completion()

        return self._execute_turn(
            [{"role": "user", "content": user_content}],
            1,
            tools,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            execute_request=_do_stream,
        )

    def create_response(
        self,
        input_items: List[InputItem],
        tools: Optional[List[Tool]] = None,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Stateless one-shot completion against arbitrary input items (no transcript mutation)."""
        return self._post_responses(
            input_items, tools, reasoning_effort=reasoning_effort, extra_body=extra_body
        )

    def compact_input(self, input_items: List[InputItem]) -> Dict[str, Any]:
        """Stateless one-shot compaction against arbitrary input items (no transcript mutation)."""
        return self._post_compact(input_items)

    def get_tool_calls(self, completion: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract ``function_call`` items from a completion's output."""
        return [i for i in (completion.get("output") or []) if i.get("type") == "function_call"]

    def reset(self) -> None:
        """Clear all loop state (transcript and counters), keeping configuration."""
        self.messages = []
        self.turn_count = 0
        self.accumulated_tokens = 0
        self.turns_since_compact = 0
        self.total_compactions = 0
        self.skipped_compactions = 0
        self.estimated_tokens_saved = 0
        self._last_input_tokens = 0
        self._observed_compaction_ratio = DEFAULT_INITIAL_COMPACTION_RATIO
        self._pending_recall_check = False

    def get_state(self) -> Dict[str, Any]:
        """Snapshot the loop state for persistence (JSON-serializable)."""
        state: Dict[str, Any] = {
            "version": 1,
            "messages": self.messages,
            "turn_count": self.turn_count,
            "accumulated_tokens": self.accumulated_tokens,
            "turns_since_compact": self.turns_since_compact,
            "total_compactions": self.total_compactions,
            "estimated_tokens_saved": self.estimated_tokens_saved,
            "last_input_tokens": self._last_input_tokens,
        }
        if self.skipped_compactions > 0:
            state["skipped_compactions"] = self.skipped_compactions
        if self._observed_compaction_ratio != DEFAULT_INITIAL_COMPACTION_RATIO:
            state["observed_compaction_ratio"] = self._observed_compaction_ratio
        if self._policy.pinned_invariants:
            state["pinned_invariants"] = list(self._policy.pinned_invariants)
        if self._pending_recall_check:
            state["pending_recall_check"] = True
        return state

    def load_state(self, state: Dict[str, Any]) -> None:
        """Restore loop state produced by ``get_state()``."""
        if state.get("version") != 1:
            raise ValueError(f"grok-loop-kit: unsupported state version {state.get('version')}")
        if "pinned_invariants" in state:
            self._policy.pinned_invariants = normalize_pinned_invariants(
                state["pinned_invariants"],
                self._policy.max_pinned_invariants,
                self._policy.max_pinned_invariant_chars,
            )
        self.messages = state.get("messages", [])
        self.turn_count = state.get("turn_count", 0)
        self.accumulated_tokens = state.get("accumulated_tokens", 0)
        self.turns_since_compact = state.get("turns_since_compact", 0)
        self.total_compactions = state.get("total_compactions", 0)
        self.skipped_compactions = state.get("skipped_compactions", 0)
        self.estimated_tokens_saved = state.get("estimated_tokens_saved", 0)
        self._last_input_tokens = state.get("last_input_tokens", 0)
        raw_ratio = state.get("observed_compaction_ratio")
        if (
            isinstance(raw_ratio, (int, float))
            and not isinstance(raw_ratio, bool)
            and math.isfinite(raw_ratio)
            and 0 < raw_ratio <= 1
        ):
            self._observed_compaction_ratio = float(raw_ratio)
        else:
            self._observed_compaction_ratio = DEFAULT_INITIAL_COMPACTION_RATIO
        self._pending_recall_check = bool(state.get("pending_recall_check", False))

    def compact(self) -> Dict[str, Any]:
        """Fold the current transcript into a compaction item."""
        return self._compact_segment(self.messages, [], "manual")

    # --- internal ---

    def _prepare_turn(self, pending_count: int, tools: Optional[List[Tool]]) -> bool:
        self.turn_count += 1
        self.turns_since_compact += 1
        if self._policy.pinned_invariants:
            self.messages = ensure_pinned_ledger(self.messages, self._policy.pinned_invariants)

        def _do_compact(
            to_compact: List[InputItem], tail: List[InputItem], projected: int
        ):
            self._compact_segment(to_compact, tail, "cliff-preflight", projected)
            return self.messages, self.accumulated_tokens

        compacted, _ = run_preflight_cliff_guard(
            policy=self._policy,
            messages=self.messages,
            pending_count=pending_count,
            accumulated_tokens=self.accumulated_tokens,
            observed_compaction_ratio=self._observed_compaction_ratio,
            instructions=self.instructions,
            tools=tools,
            compact_segment=_do_compact,
        )
        return compacted

    def _compact_segment(
        self,
        to_compact: List[InputItem],
        tail: List[InputItem],
        reason: CompactionReason,
        projected_input_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        compaction = self._post_compact(to_compact)
        fallback_pre = self._last_input_tokens if not tail else estimate_input_tokens(to_compact)
        next_compactions = self.total_compactions + 1
        outcome = apply_compaction_outcome(
            compaction=compaction,
            to_compact=to_compact,
            tail=tail,
            fallback_pre_tokens=fallback_pre,
            observed_compaction_ratio=self._observed_compaction_ratio,
            policy=self._policy,
            at_turn=self.turn_count,
            total_compactions=next_compactions,
            build_transcript=build_compacted_transcript,
        )

        self.estimated_tokens_saved += outcome.tokens_saved
        self._observed_compaction_ratio = outcome.observed_compaction_ratio
        self.messages = outcome.messages
        self.accumulated_tokens = (
            outcome.compacted_record_tokens + estimate_input_tokens(tail) if tail else 0
        )
        self.turns_since_compact = 0
        self.total_compactions = next_compactions

        if self._policy.pinned_invariants:
            self._pending_recall_check = True
            if outcome.recall_warning and self.on_recall_warning:
                self.on_recall_warning(outcome.recall_warning)

        if self.on_compact:
            self.on_compact(
                CompactionEvent(
                    totalCompactions=self.total_compactions,
                    estimatedTokensSaved=self.estimated_tokens_saved,
                    droppedMessageCount=outcome.dropped_message_count,
                    atTurn=self.turn_count,
                    compaction=compaction,
                    reason=reason,
                    projectedInputTokens=projected_input_tokens,
                )
            )
        return compaction

    def _capture_snapshot(self) -> Dict[str, Any]:
        return {
            "messages": list(self.messages),
            "turn_count": self.turn_count,
            "accumulated_tokens": self.accumulated_tokens,
            "turns_since_compact": self.turns_since_compact,
            "total_compactions": self.total_compactions,
            "skipped_compactions": self.skipped_compactions,
            "estimated_tokens_saved": self.estimated_tokens_saved,
            "_last_input_tokens": self._last_input_tokens,
            "_observed_compaction_ratio": self._observed_compaction_ratio,
            "_pending_recall_check": self._pending_recall_check,
        }

    def _restore_snapshot(self, snap: Dict[str, Any]) -> None:
        for attr, val in snap.items():
            setattr(self, attr, val)

    def _execute_turn(
        self,
        pending_items: List[InputItem],
        pending_count: int,
        tools: Optional[List[Tool]],
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        execute_request: Callable[[], Dict[str, Any]],
    ) -> CompletionWithMeta:
        del extra_body
        validate_reasoning_effort(reasoning_effort, self.model)
        snapshot = self._capture_snapshot()
        try:
            self.messages.extend(pending_items)
            preflight_compacted = self._prepare_turn(pending_count, tools)
            completion = execute_request()
            return self._finalize_turn(
                completion, preflight_compacted=preflight_compacted, tools=tools
            )
        except Exception:
            self._restore_snapshot(snapshot)
            raise

    def _finalize_turn(
        self,
        completion: Dict[str, Any],
        *,
        preflight_compacted: bool = False,
        tools: Optional[List[Tool]] = None,
    ) -> CompletionWithMeta:
        """Shared post-completion bookkeeping: preserve output, tally tokens, compact."""
        # Preserve ALL output items verbatim (messages, reasoning, function_calls).
        output = completion.get("output")
        if isinstance(output, list) and output:
            self.messages.extend(output)

        # accumulated_tokens tracks the CURRENT rendered context size (what the
        # next request would send), per xAI's "rendered context above a threshold"
        # guidance — not a running sum. Resets to 0 when compaction shrinks context.
        usage = completion.get("usage") or {}
        in_tok = usage.get("input_tokens")
        if isinstance(in_tok, (int, float)):
            self._last_input_tokens = int(in_tok)
            self.accumulated_tokens = int(in_tok) + int(usage.get("output_tokens", 0))

        if self._pending_recall_check:
            self._pending_recall_check = False
            warning = check_post_compaction_reply_recall(
                reply_text=extract_assistant_text(completion),
                completion=completion,
                invariants=self._policy.pinned_invariants,
                mode=self._policy.recall_check_mode,
                verifier=self.recall_verifier,
                at_turn=self.turn_count,
                total_compactions=self.total_compactions,
            )
            if warning and self.on_recall_warning:
                self.on_recall_warning(warning)

        current_tokens = (
            estimate_input_tokens(self.messages, self.instructions, tools)
            if self._policy.cost_policy == "cliff-aware" and self.accumulated_tokens == 0
            else self.accumulated_tokens
        )
        skip_same_turn = (
            preflight_compacted
            and self._policy.cost_policy == "cliff-aware"
            and current_tokens < self._policy.cliff_threshold
        )

        if not skip_same_turn:
            decision = evaluate_post_turn_compaction(
                policy=self._policy,
                turn_count=self.turn_count,
                compact_every=self.compact_every,
                compact_at_tokens=self.compact_at_tokens,
                current_tokens=current_tokens,
                observed_compaction_ratio=self._observed_compaction_ratio,
            )
            if decision.action == "compact":
                self._compact_segment(self.messages, [], decision.reason or "schedule")
            elif decision.action == "skip" and decision.skip_reason is not None:
                self.skipped_compactions += 1
                if self.on_compaction_skip:
                    self.on_compaction_skip(
                        CompactionSkipEvent(
                            atTurn=self.turn_count,
                            currentTokens=current_tokens,
                            projectedRemainingSavings=decision.projected_remaining_savings,
                            compactionCost=decision.compaction_cost,
                            remainingTurns=decision.remaining_turns,
                            reason=decision.skip_reason,
                        )
                    )

        return CompletionWithMeta(
            raw=completion,
            _grokLoopKit=GrokLoopKitMeta(
                turnsSinceCompact=self.turns_since_compact,
                estimatedTokensSaved=self.estimated_tokens_saved,
                totalCompactions=self.total_compactions,
            ),
        )

    def _build_responses_body(
        self,
        input_items: List[InputItem],
        tools: Optional[List[Tool]] = None,
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.model, "input": list(input_items)}
        if self.instructions:
            body["instructions"] = self.instructions
        if tools:
            body["tools"] = tools
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.extra_body:
            body.update(
                {k: v for k, v in self.extra_body.items() if v is not None and k not in PROTECTED_BODY_KEYS}
            )
        call_effort = validate_reasoning_effort(reasoning_effort, self.model)
        if call_effort is not None:
            body["reasoning"] = {"effort": call_effort}
        if extra_body:
            body.update(
                {k: v for k, v in extra_body.items() if v is not None and k not in PROTECTED_BODY_KEYS}
            )
        if stream:
            body["stream"] = True
        return body

    def _post_responses(
        self,
        input_items: List[InputItem],
        tools: Optional[List[Tool]],
        *,
        reasoning_effort: Optional[ReasoningEffort] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        body = self._build_responses_body(
            input_items, tools, reasoning_effort=reasoning_effort, extra_body=extra_body
        )
        return self._post("/responses", body)

    def _post_compact(self, input_items: List[InputItem]) -> Dict[str, Any]:
        return self._post("/responses/compact", {"model": self.model, "input": list(input_items)})

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        attempt = 0
        while True:
            try:
                return self._post_impl(
                    self.base_url, path, body, self.api_key, self.headers, self.timeout
                )
            except _RetryableHTTP as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"grok-loop-kit: POST {path} failed {exc.status}: {exc.detail}"
                    ) from exc
                time.sleep(self._backoff_s(attempt, exc.retry_after))
                attempt += 1
            except (urllib.error.URLError, TimeoutError):
                if attempt >= self.max_retries:
                    raise
                time.sleep(self._backoff_s(attempt, None))
                attempt += 1

    def _backoff_s(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after is not None:
            stripped = retry_after.strip()
            if stripped:
                try:
                    return max(0.0, float(stripped))
                except ValueError:
                    pass
                try:
                    dt = email.utils.parsedate_to_datetime(stripped)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    pass
        return (self.retry_base_ms * (2 ** attempt)) / 1000.0


def extract_assistant_text(completion: Dict[str, Any]) -> str:
    """Pull the assistant's text out of a Responses API completion."""
    parts: List[str] = []
    for item in completion.get("output") or []:
        if item.get("type") != "message":
            continue
        for c in item.get("content") or []:
            text = c.get("text")
            if isinstance(text, str):
                parts.append(text)
            elif c.get("type") == "refusal" and isinstance(c.get("refusal"), str):
                parts.append(c["refusal"])
    return "".join(parts)


def extract_compaction_text(compaction: Dict[str, Any]) -> str:
    """
    Pull the compacted text out of a compaction reply. The real API returns an
    array of items with ``encrypted_content``; mocks/gateways may return a str.
    """
    out = compaction.get("output")
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        parts: List[str] = []
        for item in out:
            enc = item.get("encrypted_content")
            if isinstance(enc, str):
                parts.append(enc)
            for c in item.get("content") or []:
                text = c.get("text")
                if isinstance(text, str):
                    parts.append(text)
        if parts:
            return "".join(parts)
    return "[COMPACTED]"


def build_compacted_transcript(compaction: Dict[str, Any]) -> List[InputItem]:
    """
    Build the post-compaction transcript. Per xAI docs, compaction ``output``
    items are spread back into ``input`` verbatim. Gateways/mocks that return a
    plain string become a single user message.
    """
    out = compaction.get("output")
    if isinstance(out, list) and out:
        return list(out)
    text = out if isinstance(out, str) else extract_compaction_text(compaction)
    return [{"role": "user", "content": text}]
