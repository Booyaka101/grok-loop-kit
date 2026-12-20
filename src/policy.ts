import type {
  CompactionReason,
  CompactionSkipReason,
  CostPolicy,
  GrokLoopOptions,
  RawCompaction,
  RawCompletion,
  RecallCheckContext,
  RecallCheckMode,
  RecallWarningEvent,
  ResponsesInputItem,
  ResponsesMessage,
  Tool,
} from './types.js';

export const PINNED_LEDGER_HEADER = '[PINNED INVARIANTS - DO NOT DROP]';

export const POLICY_DEFAULTS = {
  costPolicy: 'fixed' as CostPolicy,
  cliffTokens: 200_000,
  cliffMarginMaxTokens: 16_000,
  cliffMarginFraction: 0.1,
  expectedRemainingTurns: 4,
  compactionOutputCostMultiplier: 3,
  minCompactedTokens: 400,
  initialCompactionRatio: 0.2,
  maxPinnedInvariants: 16,
  hardMaxPinnedInvariants: 128,
  maxPinnedInvariantChars: 2000,
  hardMaxPinnedInvariantChars: 16_000,
  recallCheckMode: 'auto' as RecallCheckMode,
} as const;

const VALID_COST_POLICIES = new Set<CostPolicy>(['fixed', 'cliff-aware']);
const VALID_RECALL_MODES = new Set<RecallCheckMode>(['auto', 'reply', 'off']);

export interface ResolvedPolicyConfig {
  costPolicy: CostPolicy;
  cliffTokens: number;
  cliffMarginTokens: number;
  cliffThreshold: number;
  expectedRemainingTurns: number;
  expectedTotalTurns?: number;
  compactionOutputCostMultiplier: number;
  minCompactedTokens: number;
  maxPinnedInvariants: number;
  maxPinnedInvariantChars: number;
  pinnedInvariants: string[];
  recallCheckMode: RecallCheckMode;
}

export interface PreFlightDecision {
  shouldCompact: boolean;
  mode: 'none' | 'head' | 'full';
  projectedInputTokens: number;
  cliffThreshold: number;
  head: ResponsesInputItem[];
  tail: ResponsesInputItem[];
}

export interface PostTurnDecision {
  action: 'none' | 'compact' | 'skip';
  reason?: CompactionReason;
  skipReason?: CompactionSkipReason;
  projectedRemainingSavings: number;
  compactionCost: number;
  remainingTurns: number;
}

function assertNonNegativeNumber(value: number, name: string): void {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new Error(`grok-loop-kit: ${name} must be a finite number >= 0`);
  }
}

function resolveEnumOption<T extends string>(
  value: T | undefined,
  fallback: T,
  allowed: ReadonlySet<T>,
  name: string,
): T {
  const resolved = value ?? fallback;
  if (!allowed.has(resolved)) {
    throw new Error(
      `grok-loop-kit: invalid ${name} "${String(resolved)}"; expected one of ${[...allowed].join(', ')}`,
    );
  }
  return resolved;
}

export function resolveCostPolicy(policy?: CostPolicy): CostPolicy {
  return resolveEnumOption(policy, POLICY_DEFAULTS.costPolicy, VALID_COST_POLICIES, 'costPolicy');
}

export function resolveRecallCheckMode(mode?: RecallCheckMode): RecallCheckMode {
  return resolveEnumOption(mode, POLICY_DEFAULTS.recallCheckMode, VALID_RECALL_MODES, 'recallCheckMode');
}

/**
 * Normalize and strictly cap `pinnedInvariants` so the ledger can never bloat
 * context or silently drop entries.
 */
export function normalizePinnedInvariants(
  invariants: readonly string[] | undefined,
  maxItems: number = POLICY_DEFAULTS.maxPinnedInvariants,
  maxChars: number = POLICY_DEFAULTS.maxPinnedInvariantChars,
): string[] {
  if (
    !Number.isInteger(maxItems) ||
    maxItems < 1 ||
    maxItems > POLICY_DEFAULTS.hardMaxPinnedInvariants
  ) {
    throw new Error(
      `grok-loop-kit: maxPinnedInvariants must be an integer between 1 and ${POLICY_DEFAULTS.hardMaxPinnedInvariants}`,
    );
  }
  if (
    !Number.isInteger(maxChars) ||
    maxChars < 32 ||
    maxChars > POLICY_DEFAULTS.hardMaxPinnedInvariantChars
  ) {
    throw new Error(
      `grok-loop-kit: maxPinnedInvariantChars must be an integer between 32 and ${POLICY_DEFAULTS.hardMaxPinnedInvariantChars}`,
    );
  }
  if (!invariants || invariants.length === 0) return [];

  const deduped: string[] = [];
  const seen = new Set<string>();
  let totalChars = 0;

  for (const raw of invariants) {
    if (typeof raw !== 'string') {
      throw new Error('grok-loop-kit: pinnedInvariants entries must be strings');
    }
    const trimmed = raw.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    deduped.push(trimmed);
    totalChars += trimmed.length;
  }

  if (deduped.length > maxItems) {
    throw new Error(
      `grok-loop-kit: pinnedInvariants count (${deduped.length}) exceeds maxPinnedInvariants (${maxItems})`,
    );
  }
  if (totalChars > maxChars) {
    throw new Error(
      `grok-loop-kit: pinnedInvariants total length (${totalChars}) exceeds maxPinnedInvariantChars (${maxChars})`,
    );
  }
  return deduped;
}

export function resolvePolicyConfig(opts: Partial<GrokLoopOptions> = {}): ResolvedPolicyConfig {
  const costPolicy = resolveCostPolicy(opts.costPolicy);
  const cliffTokens = opts.cliffTokens ?? POLICY_DEFAULTS.cliffTokens;
  if (typeof cliffTokens !== 'number' || !Number.isFinite(cliffTokens) || cliffTokens < 1) {
    throw new Error('grok-loop-kit: cliffTokens must be a finite number >= 1');
  }
  const defaultMargin = Math.min(
    POLICY_DEFAULTS.cliffMarginMaxTokens,
    Math.floor(cliffTokens * POLICY_DEFAULTS.cliffMarginFraction),
  );
  const cliffMarginTokens = opts.cliffMarginTokens ?? defaultMargin;
  if (
    typeof cliffMarginTokens !== 'number' ||
    !Number.isFinite(cliffMarginTokens) ||
    cliffMarginTokens < 0 ||
    cliffMarginTokens >= cliffTokens
  ) {
    throw new Error('grok-loop-kit: cliffMarginTokens must be >= 0 and < cliffTokens');
  }

  const expectedRemainingTurns =
    opts.expectedRemainingTurns ?? POLICY_DEFAULTS.expectedRemainingTurns;
  assertNonNegativeNumber(expectedRemainingTurns, 'expectedRemainingTurns');
  if (opts.expectedTotalTurns !== undefined) {
    assertNonNegativeNumber(opts.expectedTotalTurns, 'expectedTotalTurns');
  }

  const compactionOutputCostMultiplier =
    opts.compactionOutputCostMultiplier ?? POLICY_DEFAULTS.compactionOutputCostMultiplier;
  assertNonNegativeNumber(compactionOutputCostMultiplier, 'compactionOutputCostMultiplier');

  const minCompactedTokens = opts.minCompactedTokens ?? POLICY_DEFAULTS.minCompactedTokens;
  assertNonNegativeNumber(minCompactedTokens, 'minCompactedTokens');

  const maxPinnedInvariants = opts.maxPinnedInvariants ?? POLICY_DEFAULTS.maxPinnedInvariants;
  const maxPinnedInvariantChars =
    opts.maxPinnedInvariantChars ?? POLICY_DEFAULTS.maxPinnedInvariantChars;
  const pinnedInvariants = normalizePinnedInvariants(
    opts.pinnedInvariants,
    maxPinnedInvariants,
    maxPinnedInvariantChars,
  );
  const recallCheckMode = resolveRecallCheckMode(opts.recallCheckMode);

  return {
    costPolicy,
    cliffTokens,
    cliffMarginTokens,
    cliffThreshold: cliffTokens - cliffMarginTokens,
    expectedRemainingTurns,
    expectedTotalTurns: opts.expectedTotalTurns,
    compactionOutputCostMultiplier,
    minCompactedTokens,
    maxPinnedInvariants,
    maxPinnedInvariantChars,
    pinnedInvariants,
    recallCheckMode,
  };
}

/** Deterministic token estimate (~4 chars/token) for Responses API input + instructions + tools. */
export function estimateInputTokens(
  input: readonly ResponsesInputItem[],
  instructions?: string,
  tools?: readonly Tool[],
): number {
  let chars = input.length ? JSON.stringify(input).length : 0;
  if (instructions) chars += instructions.length;
  if (tools && tools.length) chars += JSON.stringify(tools).length;
  return chars > 0 ? Math.ceil(chars / 4) : 0;
}

export function estimateCompactedTokens(
  preTokens: number,
  observedRatio: number,
  minCompactedTokens: number,
): number {
  if (preTokens <= 0) return 0;
  const scaled = Math.ceil(preTokens * observedRatio);
  return Math.min(preTokens, Math.max(minCompactedTokens, scaled));
}

export function updateObservedCompactionRatio(
  currentRatio: number,
  preTokens: number,
  recordTokens: number,
): number {
  if (preTokens <= 0 || recordTokens <= 0) return currentRatio;
  const sample = Math.min(0.85, Math.max(0.05, recordTokens / preTokens));
  return Number((currentRatio * 0.5 + sample * 0.5).toFixed(4));
}

/**
 * Split `messages` into compactable `head` and active `tail` for pre-flight
 * compaction, keeping `function_call` + `function_call_output` pairs intact so
 * tool outputs are never orphaned from their matching tool calls.
 */
export function splitPreFlightCompaction(
  messages: readonly ResponsesInputItem[],
  pendingCount = 1,
): { head: ResponsesInputItem[]; tail: ResponsesInputItem[] } {
  if (messages.length <= 1) {
    return { head: [], tail: [...messages] };
  }
  let splitIdx = Math.max(0, messages.length - Math.max(1, pendingCount));

  const callIds = new Set<string>();
  for (let i = splitIdx; i < messages.length; i++) {
    const item = messages[i];
    if (item && 'type' in item && item.type === 'function_call_output' && typeof item.call_id === 'string') {
      callIds.add(item.call_id);
    }
  }

  if (callIds.size > 0) {
    while (splitIdx > 0) {
      const prev = messages[splitIdx - 1];
      if (!prev || !('type' in prev)) break;
      if (prev.type === 'function_call_output' && typeof prev.call_id === 'string') {
        callIds.add(prev.call_id);
        splitIdx -= 1;
        continue;
      }
      if (prev.type === 'function_call') {
        const cid =
          typeof prev.call_id === 'string'
            ? prev.call_id
            : typeof prev.id === 'string'
              ? prev.id
              : '';
        if (callIds.has(cid)) {
          splitIdx -= 1;
          continue;
        }
      }
      if (prev.type === 'reasoning') {
        splitIdx -= 1;
        continue;
      }
      break;
    }
  }

  return {
    head: messages.slice(0, splitIdx),
    tail: messages.slice(splitIdx),
  };
}

/**
 * Evaluate whether pre-flight compaction must run BEFORE calling `/responses`
 * to avoid crossing the pricing cliff (`cliffTokens - cliffMarginTokens`).
 */
export function evaluatePreFlightCompaction(params: {
  policy: ResolvedPolicyConfig;
  messages: readonly ResponsesInputItem[];
  pendingCount: number;
  accumulatedTokens: number;
  observedCompactionRatio: number;
  instructions?: string;
  tools?: readonly Tool[];
}): PreFlightDecision {
  const {
    policy,
    messages,
    pendingCount,
    accumulatedTokens,
    observedCompactionRatio,
    instructions,
    tools,
  } = params;

  const clampedPending = Math.max(0, Math.min(pendingCount, messages.length));
  const pendingItems = clampedPending > 0 ? messages.slice(-clampedPending) : [];
  const pendingTokens = estimateInputTokens(pendingItems);
  const renderedTokens = estimateInputTokens(messages, instructions, tools);
  const projectedInputTokens = Math.max(accumulatedTokens + pendingTokens, renderedTokens);

  if (
    policy.costPolicy !== 'cliff-aware' ||
    messages.length === 0 ||
    projectedInputTokens < policy.cliffThreshold
  ) {
    return {
      shouldCompact: false,
      mode: 'none',
      projectedInputTokens,
      cliffThreshold: policy.cliffThreshold,
      head: [],
      tail: [],
    };
  }

  const { head, tail } = splitPreFlightCompaction(messages, clampedPending || 1);
  const tailTokens = estimateInputTokens(tail, instructions, tools);
  const ledgerItem = renderPinnedLedger(policy.pinnedInvariants);
  const ledgerTokens = ledgerItem ? estimateInputTokens([ledgerItem]) : 0;
  const headTokens = Math.max(0, projectedInputTokens - tailTokens);
  const expectedHeadAfter = estimateCompactedTokens(
    headTokens,
    observedCompactionRatio,
    policy.minCompactedTokens,
  );

  const headCompactFits =
    head.length > 0 && expectedHeadAfter + ledgerTokens + tailTokens < policy.cliffThreshold;

  return {
    shouldCompact: true,
    mode: headCompactFits ? 'head' : 'full',
    projectedInputTokens,
    cliffThreshold: policy.cliffThreshold,
    head,
    tail,
  };
}

/**
 * Decide whether to compact, skip (premature), or do nothing on a schedule /
 * budget / cliff boundary.
 */
export function evaluatePostTurnCompaction(params: {
  policy: ResolvedPolicyConfig;
  turnCount: number;
  compactEvery: number;
  compactAtTokens: number;
  currentTokens: number;
  observedCompactionRatio: number;
}): PostTurnDecision {
  const {
    policy,
    turnCount,
    compactEvery,
    compactAtTokens,
    currentTokens,
    observedCompactionRatio,
  } = params;

  const onSchedule = turnCount % compactEvery === 0;
  const overBudget = currentTokens > compactAtTokens;

  if (policy.costPolicy === 'fixed') {
    if (onSchedule || overBudget) {
      return {
        action: 'compact',
        reason: overBudget && !onSchedule ? 'budget' : 'schedule',
        projectedRemainingSavings: 0,
        compactionCost: 0,
        remainingTurns: 0,
      };
    }
    return { action: 'none', projectedRemainingSavings: 0, compactionCost: 0, remainingTurns: 0 };
  }

  const nearCliff = currentTokens >= policy.cliffThreshold;
  if (!nearCliff && !onSchedule && !overBudget) {
    return { action: 'none', projectedRemainingSavings: 0, compactionCost: 0, remainingTurns: 0 };
  }

  const remainingTurns =
    policy.expectedTotalTurns !== undefined
      ? Math.max(0, policy.expectedTotalTurns - turnCount)
      : policy.expectedRemainingTurns;

  const estimatedRecord = estimateCompactedTokens(
    currentTokens,
    observedCompactionRatio,
    policy.minCompactedTokens,
  );
  const perTurnSavings = Math.max(0, currentTokens - estimatedRecord);
  const projectedRemainingSavings = Math.floor(perTurnSavings * remainingTurns);
  const compactionOutputCost = Math.ceil(estimatedRecord * policy.compactionOutputCostMultiplier);
  const compactionCost = currentTokens + compactionOutputCost;

  if (remainingTurns <= 0) {
    return {
      action: 'skip',
      skipReason: 'no-remaining-turns',
      projectedRemainingSavings: 0,
      compactionCost,
      remainingTurns: 0,
    };
  }

  if (nearCliff) {
    return {
      action: 'compact',
      reason: 'cliff-postturn',
      projectedRemainingSavings,
      compactionCost,
      remainingTurns,
    };
  }

  if (projectedRemainingSavings <= compactionCost) {
    return {
      action: 'skip',
      skipReason: 'insufficient-savings',
      projectedRemainingSavings,
      compactionCost,
      remainingTurns,
    };
  }

  return {
    action: 'compact',
    reason: overBudget && !onSchedule ? 'budget' : 'schedule',
    projectedRemainingSavings,
    compactionCost,
    remainingTurns,
  };
}

export function isPinnedLedgerItem(item: ResponsesInputItem | undefined): boolean {
  if (!item || !('role' in item) || item.role !== 'system') return false;
  return typeof item.content === 'string' && item.content.startsWith(PINNED_LEDGER_HEADER);
}

/** Render the capped plaintext pinned-invariant ledger as a system message. */
export function renderPinnedLedger(invariants: readonly string[]): ResponsesMessage | null {
  if (!invariants.length) return null;
  const lines = [PINNED_LEDGER_HEADER, ...invariants.map((inv) => `- ${inv}`)];
  return { role: 'system', content: lines.join('\n') };
}

/**
 * Ensure exactly one canonical pinned-invariant ledger message sits right after
 * any leading verbatim `compaction` items, never modifying `encrypted_content`.
 */
export function ensurePinnedLedger(
  items: readonly ResponsesInputItem[],
  invariants: readonly string[],
): ResponsesInputItem[] {
  const ledger = renderPinnedLedger(invariants);
  if (!ledger) return [...items];

  const stripped = items.filter((item) => !isPinnedLedgerItem(item));
  let insertAt = 0;
  while (insertAt < stripped.length) {
    const item = stripped[insertAt];
    if (!item || !('type' in item) || item.type !== 'compaction') break;
    insertAt += 1;
  }
  return [...stripped.slice(0, insertAt), ledger, ...stripped.slice(insertAt)];
}

function extractPlaintextFromItems(items: readonly ResponsesInputItem[]): string {
  const parts: string[] = [];
  for (const item of items) {
    if ('content' in item) {
      if (typeof item.content === 'string') {
        parts.push(item.content);
      } else if (Array.isArray(item.content)) {
        for (const c of item.content) {
          if (c && typeof c.text === 'string') parts.push(c.text);
        }
      }
    }
  }
  return parts.join('\n');
}

function findMissingInvariants(text: string, invariants: readonly string[]): string[] {
  const lower = text.toLowerCase();
  return invariants.filter((inv) => !lower.includes(inv.toLowerCase()));
}

/**
 * Immediate post-compaction recall check:
 * - Verifies all pinned invariants survived into the post-compaction transcript.
 * - If the compactor returned plaintext (not opaque encrypted_content) and
 *   dropped invariants, reports them with `remediatedByLedger: true` when the
 *   pinned ledger restored them.
 */
export function checkCompactionRecall(params: {
  compaction: RawCompaction;
  postMessages: readonly ResponsesInputItem[];
  invariants: readonly string[];
  mode: RecallCheckMode;
  atTurn: number;
  totalCompactions: number;
}): RecallWarningEvent | null {
  const { compaction, postMessages, invariants, mode, atTurn, totalCompactions } = params;
  if (mode === 'off' || invariants.length === 0) return null;

  const transcriptText = extractPlaintextFromItems(postMessages);
  const missingFromTranscript = findMissingInvariants(transcriptText, invariants);
  if (missingFromTranscript.length > 0) {
    return {
      atTurn,
      totalCompactions,
      missingInvariants: missingFromTranscript,
      source: 'transcript-ledger',
      remediatedByLedger: false,
    };
  }

  const out = compaction.output;
  let compactionPlaintext: string | null = null;
  if (typeof out === 'string') {
    compactionPlaintext = out;
  } else if (Array.isArray(out)) {
    const hasEncrypted = out.some((item) => typeof item.encrypted_content === 'string');
    if (!hasEncrypted) {
      compactionPlaintext = extractPlaintextFromItems(out);
    }
  }

  if (compactionPlaintext !== null) {
    const droppedByCompactor = findMissingInvariants(compactionPlaintext, invariants);
    if (droppedByCompactor.length > 0) {
      return {
        atTurn,
        totalCompactions,
        missingInvariants: droppedByCompactor,
        source: 'compaction-output',
        remediatedByLedger: true,
      };
    }
  }
  return null;
}

export interface CompactionOutcome {
  messages: ResponsesInputItem[];
  tokensSaved: number;
  droppedMessageCount: number;
  compactedRecordTokens: number;
  observedCompactionRatio: number;
  recallWarning: RecallWarningEvent | null;
}

/**
 * Compute post-compaction state, attach the capped pinned-invariant ledger,
 * and run the immediate post-compaction recall check. Shared by GrokLoopClient
 * and GrokLoopChatModel.
 */
export function applyCompactionOutcome(params: {
  compaction: RawCompaction;
  toCompact: readonly ResponsesInputItem[];
  tail: readonly ResponsesInputItem[];
  fallbackPreTokens: number;
  observedCompactionRatio: number;
  policy: ResolvedPolicyConfig;
  atTurn: number;
  totalCompactions: number;
  buildTranscript: (compaction: RawCompaction) => ResponsesInputItem[];
}): CompactionOutcome {
  const {
    compaction,
    toCompact,
    tail,
    fallbackPreTokens,
    observedCompactionRatio,
    policy,
    atTurn,
    totalCompactions,
    buildTranscript,
  } = params;
  const droppedMessageCount = compaction.usage?.dropped_message_count ?? toCompact.length;
  const preTokens = compaction.usage?.input_tokens ?? fallbackPreTokens;
  const compactedRecordTokens = compaction.usage?.output_tokens ?? 0;
  const tokensSaved = Math.max(0, preTokens - compactedRecordTokens);
  const nextRatio = updateObservedCompactionRatio(
    observedCompactionRatio,
    preTokens,
    compactedRecordTokens,
  );
  const messages = ensurePinnedLedger(
    [...buildTranscript(compaction), ...tail],
    policy.pinnedInvariants,
  );
  const recallWarning = checkCompactionRecall({
    compaction,
    postMessages: messages,
    invariants: policy.pinnedInvariants,
    mode: policy.recallCheckMode,
    atTurn,
    totalCompactions,
  });
  return {
    messages,
    tokensSaved,
    droppedMessageCount,
    compactedRecordTokens,
    observedCompactionRatio: nextRatio,
    recallWarning,
  };
}

/**
 * Execute the cliff-aware pre-flight oversize guard (head-first with full
 * fallback if the compacted head + tail still meets or exceeds `cliffThreshold`).
 */
export async function runPreFlightCliffGuard(params: {
  policy: ResolvedPolicyConfig;
  messages: ResponsesInputItem[];
  pendingCount: number;
  accumulatedTokens: number;
  observedCompactionRatio: number;
  instructions?: string;
  tools?: readonly Tool[];
  compactSegment: (
    toCompact: ResponsesInputItem[],
    tail: ResponsesInputItem[],
    projectedInputTokens: number,
  ) => Promise<{ messages: ResponsesInputItem[]; accumulatedTokens: number }>;
}): Promise<{ compacted: boolean; messages: ResponsesInputItem[] }> {
  const decision = evaluatePreFlightCompaction(params);
  if (!decision.shouldCompact) {
    return { compacted: false, messages: params.messages };
  }

  if (decision.mode === 'head') {
    const afterHead = await params.compactSegment(
      decision.head,
      decision.tail,
      decision.projectedInputTokens,
    );
    const postProjected = Math.max(
      afterHead.accumulatedTokens,
      estimateInputTokens(afterHead.messages, params.instructions, params.tools),
    );
    if (postProjected >= params.policy.cliffThreshold) {
      const afterFull = await params.compactSegment(afterHead.messages, [], postProjected);
      return { compacted: true, messages: afterFull.messages };
    }
    return { compacted: true, messages: afterHead.messages };
  }

  const afterFull = await params.compactSegment(
    params.messages,
    [],
    decision.projectedInputTokens,
  );
  return { compacted: true, messages: afterFull.messages };
}

/**
 * Check the first assistant completion after a compaction against either a
 * custom `recallVerifier` or (in `reply` mode) direct invariant substring match.
 */
export function checkPostCompactionReplyRecall(params: {
  replyText: string;
  completion: RawCompletion;
  invariants: readonly string[];
  mode: RecallCheckMode;
  verifier?: (ctx: RecallCheckContext) => string[];
  atTurn: number;
  totalCompactions: number;
}): RecallWarningEvent | null {
  const { replyText, completion, invariants, mode, verifier, atTurn, totalCompactions } = params;
  if (mode === 'off' || invariants.length === 0) return null;

  if (verifier) {
    const missing = verifier({
      replyText,
      completion,
      pinnedInvariants: invariants,
      atTurn,
      totalCompactions,
    });
    if (missing.length > 0) {
      return {
        atTurn,
        totalCompactions,
        missingInvariants: missing,
        source: 'custom',
        remediatedByLedger: false,
      };
    }
    return null;
  }

  if (mode === 'reply') {
    const missing = findMissingInvariants(replyText, invariants);
    if (missing.length > 0) {
      return {
        atTurn,
        totalCompactions,
        missingInvariants: missing,
        source: 'post-compaction-reply',
        remediatedByLedger: false,
      };
    }
  }
  return null;
}
