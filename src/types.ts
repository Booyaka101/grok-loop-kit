/**
 * Types for the xAI Responses API surface that grok-loop-kit touches.
 * Kept intentionally small — we only model the fields the loop reads/writes.
 * See https://docs.x.ai/docs/models,
 * https://docs.x.ai/developers/model-capabilities/text/reasoning, and
 * https://docs.x.ai/developers/advanced-api-usage/context-compaction
 */

/** Reasoning effort level supported on the Responses API (`'none'` is rejected on `grok-4.7`). */
export type ReasoningEffort = 'none' | 'low' | 'medium' | 'high' | 'xhigh';

/** Compaction cost policy mode. `'fixed'` preserves legacy turn/budget behavior. */
export type CostPolicy = 'fixed' | 'cliff-aware';

/** Why a compaction was triggered. */
export type CompactionReason =
  | 'schedule'
  | 'budget'
  | 'cliff-preflight'
  | 'cliff-postturn'
  | 'manual';

/** Why a candidate compaction was skipped under `'cliff-aware'` mode. */
export type CompactionSkipReason = 'insufficient-savings' | 'no-remaining-turns';

/** Post-compaction recall verification mode for `pinnedInvariants`. */
export type RecallCheckMode = 'auto' | 'reply' | 'off';

/** Source of a post-compaction recall warning. */
export type RecallWarningSource =
  | 'compaction-output'
  | 'transcript-ledger'
  | 'post-compaction-reply'
  | 'custom';

/** Reasoning configuration sent on POST /v1/responses requests. */
export interface ReasoningConfig {
  effort?: ReasoningEffort;
}

/** A plain chat message in the Responses API `input` array. */
export interface ResponsesMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
}

/**
 * A compaction item, returned by /responses/compact and passed back VERBATIM
 * into the next /responses `input`. `encrypted_content` is opaque — never modify.
 */
export interface CompactionItem {
  type: 'compaction';
  id?: string;
  encrypted_content?: string;
  [key: string]: unknown;
}

/** A tool/function call emitted by the model in a completion's `output`. */
export interface FunctionCallItem {
  type: 'function_call';
  call_id?: string;
  name?: string;
  arguments?: string;
  id?: string;
  [key: string]: unknown;
}

/** The result of executing a tool call, fed back into `input`. */
export interface FunctionCallOutputItem {
  type: 'function_call_output';
  call_id: string;
  output: string;
}

/** One item in a Responses API `output` array. */
export interface ResponseOutputItem {
  type: string;
  role?: string;
  content?: Array<{ type: string; text?: string; [key: string]: unknown }>;
  [key: string]: unknown;
}

/**
 * Any item that may appear in the Responses API `input` array. The transcript
 * grok-loop-kit maintains is heterogeneous: user/assistant messages, verbatim
 * assistant output items (incl. tool calls), compaction items, and tool results.
 */
export type ResponsesInputItem =
  | ResponsesMessage
  | ResponseOutputItem
  | CompactionItem
  | FunctionCallOutputItem;

/** A tool definition passed through to the Responses API untouched. */
export interface Tool {
  type: string;
  [key: string]: unknown;
}

/** The result of executing one tool call, submitted via `sendToolOutputs`. */
export interface ToolOutput {
  call_id: string;
  output: string;
}

/** Token accounting returned by both /responses and /responses/compact. */
export interface Usage {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  /** compaction only: number of messages folded into the compaction record */
  dropped_message_count?: number;
  [key: string]: unknown;
}

/** The raw POST /v1/responses reply. */
export interface RawCompletion {
  id?: string;
  object?: string;
  status?: string;
  created_at?: number;
  model?: string;
  output?: ResponseOutputItem[];
  usage?: Usage;
  [key: string]: unknown;
}

/**
 * The raw POST /v1/responses/compact reply. Per the docs the real API returns
 * `output` as an array of compaction items carrying `encrypted_content`; some
 * gateways / mocks return a plain string. We accept both.
 */
export interface RawCompaction {
  id?: string;
  object?: string;
  model?: string;
  output?: string | ResponseOutputItem[];
  usage?: Usage;
  [key: string]: unknown;
}

/** Bookkeeping attached to every completion GrokLoopClient returns. */
export interface GrokLoopKitMeta {
  /** Turns elapsed since the most recent compaction (0 on a turn that compacted). */
  turnsSinceCompact: number;
  /** Cumulative estimate of context tokens removed by compaction so far. */
  estimatedTokensSaved: number;
  /** Number of compactions performed over this client's lifetime. */
  totalCompactions: number;
}

/** Details passed to the `onCompact` hook each time a compaction runs. */
export interface CompactionEvent {
  totalCompactions: number;
  estimatedTokensSaved: number;
  /** Messages folded into this compaction (from usage.dropped_message_count). */
  droppedMessageCount: number;
  /** Turn number at which this compaction occurred. */
  atTurn: number;
  /** The raw compaction reply. */
  compaction: RawCompaction;
  /** Trigger reason for this compaction. */
  reason?: CompactionReason;
  /** Projected next-request input tokens when triggered by pre-flight cliff guard. */
  projectedInputTokens?: number;
}

/** Details passed to `onCompactionSkip` when cliff-aware mode skips a premature compaction. */
export interface CompactionSkipEvent {
  atTurn: number;
  currentTokens: number;
  projectedRemainingSavings: number;
  compactionCost: number;
  remainingTurns: number;
  reason: CompactionSkipReason;
}

/** Context passed to a custom `recallVerifier` on the first reply after compaction. */
export interface RecallCheckContext {
  replyText: string;
  completion: RawCompletion;
  pinnedInvariants: readonly string[];
  atTurn: number;
  totalCompactions: number;
}

/** Details passed to `onRecallWarning` when a pinned invariant fails a recall check. */
export interface RecallWarningEvent {
  atTurn: number;
  totalCompactions: number;
  missingInvariants: string[];
  source: RecallWarningSource;
  /** True when the compactor dropped plaintext invariants but the pinned ledger re-injected them. */
  remediatedByLedger: boolean;
}

/** A Responses API completion with grok-loop-kit bookkeeping attached. */
export type CompletionWithMeta = RawCompletion & {
  _grokLoopKit: GrokLoopKitMeta;
};

/**
 * Serializable snapshot of a client's loop state. Use `getState()`/`loadState()`
 * to persist and resume a conversation across processes (e.g. a durable agent).
 */
export interface GrokLoopState {
  version: 1;
  messages: ResponsesInputItem[];
  turnCount: number;
  accumulatedTokens: number;
  turnsSinceCompact: number;
  totalCompactions: number;
  estimatedTokensSaved: number;
  lastInputTokens: number;
  skippedCompactions?: number;
  observedCompactionRatio?: number;
  pinnedInvariants?: string[];
  pendingRecallCheck?: boolean;
}

/** Per-call options for send/stream methods. */
export interface CallOptions {
  /** Tools available to the model this turn. */
  tools?: Tool[];
  /** Abort this request (combined with the client's `timeoutMs`). */
  signal?: AbortSignal;
  /** Reasoning config overriding the client default for this request. */
  reasoning?: ReasoningConfig;
  /** Shorthand for `reasoning: { effort }` for this request. */
  reasoningEffort?: ReasoningEffort;
  /** Extra top-level body fields merged into this request (e.g. temperature). */
  extraBody?: Record<string, unknown>;
}

/** Constructor options for GrokLoopClient. */
export interface GrokLoopOptions {
  /** Compact every this many turns. Default 8. */
  compactEvery?: number;
  /** Compact once accumulated tokens exceed this. Default 8000. */
  compactAtTokens?: number;
  /**
   * Compaction policy: `'fixed'` (default, legacy cadence + budget) or
   * `'cliff-aware'` (pre-flight 200k cliff guard + skip premature compactions).
   */
  costPolicy?: CostPolicy;
  /** Input-token pricing cliff threshold for `'cliff-aware'` mode. Default 200000. */
  cliffTokens?: number;
  /**
   * Safety headroom below `cliffTokens` where pre-flight compaction triggers.
   * Defaults to `min(16000, floor(cliffTokens * 0.1))`.
   */
  cliffMarginTokens?: number;
  /**
   * Expected remaining turns after the current turn when estimating compaction
   * break-even in `'cliff-aware'` mode. Default 4. Overridden by `expectedTotalTurns`.
   */
  expectedRemainingTurns?: number;
  /** Optional total planned turns; if set, remaining turns = max(0, expectedTotalTurns - turnCount). */
  expectedTotalTurns?: number;
  /**
   * Ratio of compaction output token price to input token price (Grok 4.7 is $6/$2 = 3).
   * Default 3.
   */
  compactionOutputCostMultiplier?: number;
  /** Minimum estimated token size of a compacted record for break-even math. Default 400. */
  minCompactedTokens?: number;
  /** Called synchronously when `'cliff-aware'` mode skips a premature compaction. */
  onCompactionSkip?: (event: CompactionSkipEvent) => void;
  /**
   * Optional capped plaintext invariants preserved verbatim across compaction
   * boundaries in a dedicated ledger message.
   */
  pinnedInvariants?: string[];
  /** Strict maximum number of pinned invariants. Default 16 (max 128). */
  maxPinnedInvariants?: number;
  /** Strict maximum total characters across pinned invariants. Default 2000 (max 16000). */
  maxPinnedInvariantChars?: number;
  /** Post-compaction recall check mode: `'auto'` (default), `'reply'`, or `'off'`. */
  recallCheckMode?: RecallCheckMode;
  /** Optional custom verifier returning missing invariants on the first reply after compaction. */
  recallVerifier?: (ctx: RecallCheckContext) => string[];
  /** Called synchronously when a post-compaction recall check detects missing invariants. */
  onRecallWarning?: (event: RecallWarningEvent) => void;
  /** Model id. Default 'grok-4.7'. */
  model?: string;
  /** API base URL. Default 'https://api.x.ai/v1'. */
  baseUrl?: string;
  /** Optional system prompt sent as `instructions`. */
  instructions?: string;
  /** Default reasoning config sent on `/v1/responses` calls. */
  reasoning?: ReasoningConfig;
  /** Shorthand for `reasoning: { effort }`. */
  reasoningEffort?: ReasoningEffort;
  /** Extra HTTP headers merged into every request. */
  headers?: Record<string, string>;
  /** Per-request timeout in ms. Omit for no timeout. */
  timeoutMs?: number;
  /** Retries on 429/5xx/network errors. Default 2. */
  maxRetries?: number;
  /** Base backoff in ms for retries (exponential). Default 500. */
  retryBaseMs?: number;
  /** Called synchronously each time a compaction completes. */
  onCompact?: (event: CompactionEvent) => void;
  /** Extra top-level body fields merged into every request (e.g. temperature, max_output_tokens). */
  extraBody?: Record<string, unknown>;
  /** Injectable fetch (for tests). Defaults to global fetch. */
  fetch?: typeof fetch;
}
