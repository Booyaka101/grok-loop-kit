"""
Cliff-aware compaction controller, pre-flight oversize guard, and capped
pinned-invariant ledger for grok-loop-kit.

Shared by ``GrokLoopClient`` and ``GrokLoopChatModel`` to keep policy math,
atomic tool-call splitting, ledger injection, and recall verification in one
place. Zero external dependencies (Python 3.9+).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

InputItem = Dict[str, Any]
Tool = Dict[str, Any]
CostPolicy = Literal["fixed", "cliff-aware"]
CompactionReason = Literal[
    "schedule", "budget", "cliff-preflight", "cliff-postturn", "manual"
]
CompactionSkipReason = Literal["insufficient-savings", "no-remaining-turns"]
RecallCheckMode = Literal["auto", "reply", "off"]
RecallWarningSource = Literal[
    "compaction-output", "transcript-ledger", "post-compaction-reply", "custom"
]

PINNED_LEDGER_HEADER = "[PINNED INVARIANTS - DO NOT DROP]"

DEFAULT_COST_POLICY: CostPolicy = "fixed"
DEFAULT_CLIFF_TOKENS = 200_000
DEFAULT_CLIFF_MARGIN_MAX_TOKENS = 16_000
DEFAULT_CLIFF_MARGIN_FRACTION = 0.1
DEFAULT_EXPECTED_REMAINING_TURNS = 4
DEFAULT_COMPACTION_OUTPUT_COST_MULTIPLIER = 3.0
DEFAULT_MIN_COMPACTED_TOKENS = 400
DEFAULT_INITIAL_COMPACTION_RATIO = 0.2
DEFAULT_MAX_PINNED_INVARIANTS = 16
HARD_MAX_PINNED_INVARIANTS = 128
DEFAULT_MAX_PINNED_INVARIANT_CHARS = 2000
HARD_MAX_PINNED_INVARIANT_CHARS = 16_000
DEFAULT_RECALL_CHECK_MODE: RecallCheckMode = "auto"

VALID_COST_POLICIES = frozenset({"fixed", "cliff-aware"})
VALID_RECALL_MODES = frozenset({"auto", "reply", "off"})


@dataclass
class CompactionSkipEvent:
    """Details passed to ``on_compaction_skip`` when cliff-aware mode skips compaction."""

    atTurn: int
    currentTokens: int
    projectedRemainingSavings: int
    compactionCost: int
    remainingTurns: int
    reason: CompactionSkipReason


@dataclass
class RecallCheckContext:
    """Context passed to a custom ``recall_verifier`` on the first reply after compaction."""

    replyText: str
    completion: Dict[str, Any]
    pinnedInvariants: Tuple[str, ...]
    atTurn: int
    totalCompactions: int


@dataclass
class RecallWarningEvent:
    """Details passed to ``on_recall_warning`` when a pinned invariant fails recall."""

    atTurn: int
    totalCompactions: int
    missingInvariants: List[str]
    source: RecallWarningSource
    remediatedByLedger: bool


@dataclass
class ResolvedPolicyConfig:
    cost_policy: CostPolicy
    cliff_tokens: int
    cliff_margin_tokens: int
    cliff_threshold: int
    expected_remaining_turns: int
    expected_total_turns: Optional[int]
    compaction_output_cost_multiplier: float
    min_compacted_tokens: int
    max_pinned_invariants: int
    max_pinned_invariant_chars: int
    pinned_invariants: List[str] = field(default_factory=list)
    recall_check_mode: RecallCheckMode = DEFAULT_RECALL_CHECK_MODE


@dataclass
class PreFlightDecision:
    should_compact: bool
    mode: Literal["none", "head", "full"]
    projected_input_tokens: int
    cliff_threshold: int
    head: List[InputItem]
    tail: List[InputItem]


@dataclass
class PostTurnDecision:
    action: Literal["none", "compact", "skip"]
    reason: Optional[CompactionReason] = None
    skip_reason: Optional[CompactionSkipReason] = None
    projected_remaining_savings: int = 0
    compaction_cost: int = 0
    remaining_turns: int = 0


@dataclass
class CompactionOutcome:
    messages: List[InputItem]
    tokens_saved: int
    dropped_message_count: int
    compacted_record_tokens: int
    observed_compaction_ratio: float
    recall_warning: Optional[RecallWarningEvent]


def _assert_non_negative_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"grok-loop-kit: {name} must be a finite number >= 0")
    return float(value)


def _resolve_enum(
    value: Optional[str], fallback: str, allowed: frozenset, name: str
) -> str:
    resolved = fallback if value is None else value
    if not isinstance(resolved, str) or resolved not in allowed:
        expected = ", ".join(sorted(allowed))
        raise ValueError(f"grok-loop-kit: invalid {name} {resolved!r}; expected one of {expected}")
    return resolved


def resolve_cost_policy(policy: Optional[str]) -> CostPolicy:
    return _resolve_enum(policy, DEFAULT_COST_POLICY, VALID_COST_POLICIES, "cost_policy")  # type: ignore[return-value]


def resolve_recall_check_mode(mode: Optional[str]) -> RecallCheckMode:
    return _resolve_enum(mode, DEFAULT_RECALL_CHECK_MODE, VALID_RECALL_MODES, "recall_check_mode")  # type: ignore[return-value]


def normalize_pinned_invariants(
    invariants: Optional[Sequence[str]],
    max_items: int = DEFAULT_MAX_PINNED_INVARIANTS,
    max_chars: int = DEFAULT_MAX_PINNED_INVARIANT_CHARS,
) -> List[str]:
    """Normalize and strictly cap ``pinned_invariants`` to prevent context bloat."""
    if (
        isinstance(max_items, bool)
        or not isinstance(max_items, int)
        or max_items < 1
        or max_items > HARD_MAX_PINNED_INVARIANTS
    ):
        raise ValueError(
            f"grok-loop-kit: max_pinned_invariants must be an integer between 1 and {HARD_MAX_PINNED_INVARIANTS}"
        )
    if (
        isinstance(max_chars, bool)
        or not isinstance(max_chars, int)
        or max_chars < 32
        or max_chars > HARD_MAX_PINNED_INVARIANT_CHARS
    ):
        raise ValueError(
            f"grok-loop-kit: max_pinned_invariant_chars must be an integer between 32 and {HARD_MAX_PINNED_INVARIANT_CHARS}"
        )
    if not invariants:
        return []

    deduped: List[str] = []
    seen = set()
    total_chars = 0
    for raw in invariants:
        if not isinstance(raw, str):
            raise ValueError("grok-loop-kit: pinned_invariants entries must be strings")
        trimmed = raw.strip()
        if not trimmed or trimmed in seen:
            continue
        seen.add(trimmed)
        deduped.append(trimmed)
        total_chars += len(trimmed)

    if len(deduped) > max_items:
        raise ValueError(
            f"grok-loop-kit: pinned_invariants count ({len(deduped)}) exceeds max_pinned_invariants ({max_items})"
        )
    if total_chars > max_chars:
        raise ValueError(
            f"grok-loop-kit: pinned_invariants total length ({total_chars}) exceeds max_pinned_invariant_chars ({max_chars})"
        )
    return deduped


def resolve_policy_config(
    *,
    cost_policy: Optional[str] = None,
    cliff_tokens: int = DEFAULT_CLIFF_TOKENS,
    cliff_margin_tokens: Optional[int] = None,
    expected_remaining_turns: int = DEFAULT_EXPECTED_REMAINING_TURNS,
    expected_total_turns: Optional[int] = None,
    compaction_output_cost_multiplier: float = DEFAULT_COMPACTION_OUTPUT_COST_MULTIPLIER,
    min_compacted_tokens: int = DEFAULT_MIN_COMPACTED_TOKENS,
    pinned_invariants: Optional[Sequence[str]] = None,
    max_pinned_invariants: int = DEFAULT_MAX_PINNED_INVARIANTS,
    max_pinned_invariant_chars: int = DEFAULT_MAX_PINNED_INVARIANT_CHARS,
    recall_check_mode: Optional[str] = None,
) -> ResolvedPolicyConfig:
    resolved_policy = resolve_cost_policy(cost_policy)
    if (
        isinstance(cliff_tokens, bool)
        or not isinstance(cliff_tokens, (int, float))
        or not math.isfinite(cliff_tokens)
        or cliff_tokens < 1
    ):
        raise ValueError("grok-loop-kit: cliff_tokens must be a finite number >= 1")
    cliff_tokens_int = int(cliff_tokens)

    default_margin = min(
        DEFAULT_CLIFF_MARGIN_MAX_TOKENS,
        int(cliff_tokens_int * DEFAULT_CLIFF_MARGIN_FRACTION),
    )
    margin = default_margin if cliff_margin_tokens is None else cliff_margin_tokens
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or margin < 0
        or margin >= cliff_tokens_int
    ):
        raise ValueError("grok-loop-kit: cliff_margin_tokens must be >= 0 and < cliff_tokens")
    margin_int = int(margin)

    _assert_non_negative_number(expected_remaining_turns, "expected_remaining_turns")
    if expected_total_turns is not None:
        _assert_non_negative_number(expected_total_turns, "expected_total_turns")
    mult = _assert_non_negative_number(
        compaction_output_cost_multiplier, "compaction_output_cost_multiplier"
    )
    min_tok = int(_assert_non_negative_number(min_compacted_tokens, "min_compacted_tokens"))

    normalized_invariants = normalize_pinned_invariants(
        pinned_invariants, max_pinned_invariants, max_pinned_invariant_chars
    )
    resolved_recall = resolve_recall_check_mode(recall_check_mode)

    return ResolvedPolicyConfig(
        cost_policy=resolved_policy,
        cliff_tokens=cliff_tokens_int,
        cliff_margin_tokens=margin_int,
        cliff_threshold=cliff_tokens_int - margin_int,
        expected_remaining_turns=int(expected_remaining_turns),
        expected_total_turns=None if expected_total_turns is None else int(expected_total_turns),
        compaction_output_cost_multiplier=mult,
        min_compacted_tokens=min_tok,
        max_pinned_invariants=max_pinned_invariants,
        max_pinned_invariant_chars=max_pinned_invariant_chars,
        pinned_invariants=normalized_invariants,
        recall_check_mode=resolved_recall,
    )


def estimate_input_tokens(
    input_items: Sequence[InputItem],
    instructions: Optional[str] = None,
    tools: Optional[Sequence[Tool]] = None,
) -> int:
    """Deterministic token estimate (~4 chars/token) for input + instructions + tools."""
    chars = len(json.dumps(list(input_items), separators=(",", ":"))) if input_items else 0
    if instructions:
        chars += len(instructions)
    if tools:
        chars += len(json.dumps(list(tools), separators=(",", ":")))
    return math.ceil(chars / 4) if chars > 0 else 0


def estimate_compacted_tokens(
    pre_tokens: int, observed_ratio: float, min_compacted_tokens: int
) -> int:
    if pre_tokens <= 0:
        return 0
    scaled = math.ceil(pre_tokens * observed_ratio)
    return min(pre_tokens, max(min_compacted_tokens, scaled))


def update_observed_compaction_ratio(
    current_ratio: float, pre_tokens: int, record_tokens: int
) -> float:
    if pre_tokens <= 0 or record_tokens <= 0:
        return current_ratio
    sample = min(0.85, max(0.05, record_tokens / pre_tokens))
    return round(current_ratio * 0.5 + sample * 0.5, 4)


def split_preflight_compaction(
    messages: Sequence[InputItem], pending_count: int = 1
) -> Tuple[List[InputItem], List[InputItem]]:
    """
    Split messages into compactable head and active tail, keeping
    ``function_call`` + ``function_call_output`` pairs intact.
    """
    items = list(messages)
    if len(items) <= 1:
        return [], items

    split_idx = max(0, len(items) - max(1, pending_count))
    call_ids = {
        item["call_id"]
        for item in items[split_idx:]
        if isinstance(item, Mapping)
        and item.get("type") == "function_call_output"
        and isinstance(item.get("call_id"), str)
    }

    if call_ids:
        while split_idx > 0:
            prev = items[split_idx - 1]
            if not isinstance(prev, Mapping):
                break
            prev_type = prev.get("type")
            if prev_type == "function_call_output" and isinstance(prev.get("call_id"), str):
                call_ids.add(prev["call_id"])
                split_idx -= 1
                continue
            if prev_type == "function_call":
                cid = prev.get("call_id") or prev.get("id") or ""
                if isinstance(cid, str) and cid in call_ids:
                    split_idx -= 1
                    continue
            if prev_type == "reasoning":
                split_idx -= 1
                continue
            break

    return items[:split_idx], items[split_idx:]


def evaluate_preflight_compaction(
    *,
    policy: ResolvedPolicyConfig,
    messages: Sequence[InputItem],
    pending_count: int,
    accumulated_tokens: int,
    observed_compaction_ratio: float,
    instructions: Optional[str] = None,
    tools: Optional[Sequence[Tool]] = None,
) -> PreFlightDecision:
    clamped_pending = max(0, min(pending_count, len(messages)))
    pending_items = list(messages[-clamped_pending:]) if clamped_pending > 0 else []
    pending_tokens = estimate_input_tokens(pending_items)
    rendered_tokens = estimate_input_tokens(messages, instructions, tools)
    projected = max(accumulated_tokens + pending_tokens, rendered_tokens)

    if (
        policy.cost_policy != "cliff-aware"
        or not messages
        or projected < policy.cliff_threshold
    ):
        return PreFlightDecision(
            should_compact=False,
            mode="none",
            projected_input_tokens=projected,
            cliff_threshold=policy.cliff_threshold,
            head=[],
            tail=[],
        )

    head, tail = split_preflight_compaction(messages, clamped_pending or 1)
    tail_tokens = estimate_input_tokens(tail, instructions, tools)
    ledger = render_pinned_ledger(policy.pinned_invariants)
    ledger_tokens = estimate_input_tokens([ledger]) if ledger else 0
    head_tokens = max(0, projected - tail_tokens)
    expected_head_after = estimate_compacted_tokens(
        head_tokens, observed_compaction_ratio, policy.min_compacted_tokens
    )
    head_fits = (
        len(head) > 0
        and expected_head_after + ledger_tokens + tail_tokens < policy.cliff_threshold
    )
    return PreFlightDecision(
        should_compact=True,
        mode="head" if head_fits else "full",
        projected_input_tokens=projected,
        cliff_threshold=policy.cliff_threshold,
        head=head,
        tail=tail,
    )


def evaluate_post_turn_compaction(
    *,
    policy: ResolvedPolicyConfig,
    turn_count: int,
    compact_every: int,
    compact_at_tokens: int,
    current_tokens: int,
    observed_compaction_ratio: float,
) -> PostTurnDecision:
    on_schedule = turn_count % compact_every == 0
    over_budget = current_tokens > compact_at_tokens

    if policy.cost_policy == "fixed":
        if on_schedule or over_budget:
            return PostTurnDecision(
                action="compact",
                reason="budget" if (over_budget and not on_schedule) else "schedule",
            )
        return PostTurnDecision(action="none")

    near_cliff = current_tokens >= policy.cliff_threshold
    if not near_cliff and not on_schedule and not over_budget:
        return PostTurnDecision(action="none")

    remaining_turns = (
        max(0, policy.expected_total_turns - turn_count)
        if policy.expected_total_turns is not None
        else policy.expected_remaining_turns
    )
    estimated_record = estimate_compacted_tokens(
        current_tokens, observed_compaction_ratio, policy.min_compacted_tokens
    )
    per_turn_savings = max(0, current_tokens - estimated_record)
    projected_savings = int(per_turn_savings * remaining_turns)
    compaction_output_cost = math.ceil(
        estimated_record * policy.compaction_output_cost_multiplier
    )
    compaction_cost = current_tokens + compaction_output_cost

    if remaining_turns <= 0:
        return PostTurnDecision(
            action="skip",
            skip_reason="no-remaining-turns",
            projected_remaining_savings=0,
            compaction_cost=compaction_cost,
            remaining_turns=0,
        )

    if near_cliff:
        return PostTurnDecision(
            action="compact",
            reason="cliff-postturn",
            projected_remaining_savings=projected_savings,
            compaction_cost=compaction_cost,
            remaining_turns=remaining_turns,
        )

    if projected_savings <= compaction_cost:
        return PostTurnDecision(
            action="skip",
            skip_reason="insufficient-savings",
            projected_remaining_savings=projected_savings,
            compaction_cost=compaction_cost,
            remaining_turns=remaining_turns,
        )

    return PostTurnDecision(
        action="compact",
        reason="budget" if (over_budget and not on_schedule) else "schedule",
        projected_remaining_savings=projected_savings,
        compaction_cost=compaction_cost,
        remaining_turns=remaining_turns,
    )


def is_pinned_ledger_item(item: Any) -> bool:
    return (
        isinstance(item, Mapping)
        and item.get("role") == "system"
        and isinstance(item.get("content"), str)
        and item["content"].startswith(PINNED_LEDGER_HEADER)
    )


def render_pinned_ledger(invariants: Sequence[str]) -> Optional[InputItem]:
    if not invariants:
        return None
    lines = [PINNED_LEDGER_HEADER, *(f"- {inv}" for inv in invariants)]
    return {"role": "system", "content": "\n".join(lines)}


def ensure_pinned_ledger(
    items: Sequence[InputItem], invariants: Sequence[str]
) -> List[InputItem]:
    """Place one canonical pinned-invariant ledger right after leading compaction items."""
    ledger = render_pinned_ledger(invariants)
    if ledger is None:
        return list(items)
    stripped = [item for item in items if not is_pinned_ledger_item(item)]
    insert_at = 0
    while (
        insert_at < len(stripped)
        and isinstance(stripped[insert_at], Mapping)
        and stripped[insert_at].get("type") == "compaction"
    ):
        insert_at += 1
    return [*stripped[:insert_at], ledger, *stripped[insert_at:]]


def _extract_plaintext(items: Sequence[InputItem]) -> str:
    parts: List[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
    return "\n".join(parts)


def _find_missing_invariants(text: str, invariants: Sequence[str]) -> List[str]:
    lower = text.lower()
    return [inv for inv in invariants if inv.lower() not in lower]


def check_compaction_recall(
    *,
    compaction: Mapping[str, Any],
    post_messages: Sequence[InputItem],
    invariants: Sequence[str],
    mode: RecallCheckMode,
    at_turn: int,
    total_compactions: int,
) -> Optional[RecallWarningEvent]:
    if mode == "off" or not invariants:
        return None

    missing_in_transcript = _find_missing_invariants(
        _extract_plaintext(post_messages), invariants
    )
    if missing_in_transcript:
        return RecallWarningEvent(
            atTurn=at_turn,
            totalCompactions=total_compactions,
            missingInvariants=missing_in_transcript,
            source="transcript-ledger",
            remediatedByLedger=False,
        )

    out = compaction.get("output")
    compaction_plaintext: Optional[str] = None
    if isinstance(out, str):
        compaction_plaintext = out
    elif isinstance(out, list):
        has_encrypted = any(
            isinstance(item, Mapping) and isinstance(item.get("encrypted_content"), str)
            for item in out
        )
        if not has_encrypted:
            compaction_plaintext = _extract_plaintext(out)

    if compaction_plaintext is not None:
        dropped = _find_missing_invariants(compaction_plaintext, invariants)
        if dropped:
            return RecallWarningEvent(
                atTurn=at_turn,
                totalCompactions=total_compactions,
                missingInvariants=dropped,
                source="compaction-output",
                remediatedByLedger=True,
            )
    return None


def check_post_compaction_reply_recall(
    *,
    reply_text: str,
    completion: Dict[str, Any],
    invariants: Sequence[str],
    mode: RecallCheckMode,
    verifier: Optional[Callable[[RecallCheckContext], List[str]]],
    at_turn: int,
    total_compactions: int,
) -> Optional[RecallWarningEvent]:
    if mode == "off" or not invariants:
        return None

    if verifier is not None:
        missing = verifier(
            RecallCheckContext(
                replyText=reply_text,
                completion=completion,
                pinnedInvariants=tuple(invariants),
                atTurn=at_turn,
                totalCompactions=total_compactions,
            )
        )
        if missing:
            return RecallWarningEvent(
                atTurn=at_turn,
                totalCompactions=total_compactions,
                missingInvariants=list(missing),
                source="custom",
                remediatedByLedger=False,
            )
        return None

    if mode == "reply":
        missing = _find_missing_invariants(reply_text, invariants)
        if missing:
            return RecallWarningEvent(
                atTurn=at_turn,
                totalCompactions=total_compactions,
                missingInvariants=missing,
                source="post-compaction-reply",
                remediatedByLedger=False,
            )
    return None


def apply_compaction_outcome(
    *,
    compaction: Dict[str, Any],
    to_compact: Sequence[InputItem],
    tail: Sequence[InputItem],
    fallback_pre_tokens: int,
    observed_compaction_ratio: float,
    policy: ResolvedPolicyConfig,
    at_turn: int,
    total_compactions: int,
    build_transcript: Callable[[Dict[str, Any]], List[InputItem]],
) -> CompactionOutcome:
    """Shared post-compaction accounting, ledger attachment, and recall verification."""
    usage = compaction.get("usage") or {}
    dropped = int(usage.get("dropped_message_count", len(to_compact)))
    raw_pre = usage.get("input_tokens")
    pre_tokens = int(raw_pre) if isinstance(raw_pre, (int, float)) else fallback_pre_tokens
    record_tokens = int(usage.get("output_tokens") or 0)
    tokens_saved = max(0, pre_tokens - record_tokens)
    next_ratio = update_observed_compaction_ratio(
        observed_compaction_ratio, pre_tokens, record_tokens
    )
    messages = ensure_pinned_ledger(
        [*build_transcript(compaction), *tail], policy.pinned_invariants
    )
    warning = check_compaction_recall(
        compaction=compaction,
        post_messages=messages,
        invariants=policy.pinned_invariants,
        mode=policy.recall_check_mode,
        at_turn=at_turn,
        total_compactions=total_compactions,
    )
    return CompactionOutcome(
        messages=messages,
        tokens_saved=tokens_saved,
        dropped_message_count=dropped,
        compacted_record_tokens=record_tokens,
        observed_compaction_ratio=next_ratio,
        recall_warning=warning,
    )


def run_preflight_cliff_guard(
    *,
    policy: ResolvedPolicyConfig,
    messages: List[InputItem],
    pending_count: int,
    accumulated_tokens: int,
    observed_compaction_ratio: float,
    instructions: Optional[str],
    tools: Optional[Sequence[Tool]],
    compact_segment: Callable[
        [List[InputItem], List[InputItem], int], Tuple[List[InputItem], int]
    ],
) -> Tuple[bool, List[InputItem]]:
    """Run pre-flight cliff guard (head-first with full fallback if still over threshold)."""
    decision = evaluate_preflight_compaction(
        policy=policy,
        messages=messages,
        pending_count=pending_count,
        accumulated_tokens=accumulated_tokens,
        observed_compaction_ratio=observed_compaction_ratio,
        instructions=instructions,
        tools=tools,
    )
    if not decision.should_compact:
        return False, messages

    if decision.mode == "head":
        after_msgs, after_acc = compact_segment(
            decision.head, decision.tail, decision.projected_input_tokens
        )
        post_projected = max(
            after_acc, estimate_input_tokens(after_msgs, instructions, tools)
        )
        if post_projected >= policy.cliff_threshold:
            after_msgs, _ = compact_segment(after_msgs, [], post_projected)
        return True, after_msgs

    after_msgs, _ = compact_segment(messages, [], decision.projected_input_tokens)
    return True, after_msgs
