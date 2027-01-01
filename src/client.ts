import type {
  CallOptions,
  CompactionItem,
  CompactionReason,
  CompletionWithMeta,
  CostPolicy,
  FunctionCallItem,
  GrokLoopOptions,
  GrokLoopState,
  RawCompaction,
  RawCompletion,
  ReasoningConfig,
  ReasoningEffort,
  ResponsesInputItem,
  Tool,
  ToolOutput,
} from './types.js';
import {
  POLICY_DEFAULTS,
  applyCompactionOutcome,
  checkPostCompactionReplyRecall,
  ensurePinnedLedger,
  estimateInputTokens,
  evaluatePostTurnCompaction,
  normalizePinnedInvariants,
  resolvePolicyConfig,
  runPreFlightCliffGuard,
  type ResolvedPolicyConfig,
} from './policy.js';

/** Per-request overrides threaded through the HTTP layer. */
type PerCall = Omit<CallOptions, 'tools'>;

const DEFAULTS = {
  compactEvery: 8,
  compactAtTokens: 8000,
  model: 'grok-4.7',
  baseUrl: 'https://api.x.ai/v1',
  maxRetries: 2,
  retryBaseMs: 500,
} as const;

const BASE_REASONING_EFFORTS = new Set<ReasoningEffort>(['low', 'medium', 'high', 'xhigh']);
const RETRYABLE_STATUS = new Set([429, 500, 502, 503, 504]);
const PROTECTED_BODY_KEYS = new Set(['input', 'stream']);

interface TurnSnapshot {
  messages: ResponsesInputItem[];
  turnCount: number;
  accumulatedTokens: number;
  turnsSinceCompact: number;
  totalCompactions: number;
  skippedCompactions: number;
  estimatedTokensSaved: number;
  lastInputTokens: number;
  observedCompactionRatio: number;
  pendingRecallCheck: boolean;
}

function createAbortError(signal?: AbortSignal): Error {
  if (signal?.reason instanceof Error) return signal.reason;
  const err = new Error(
    signal?.reason !== undefined ? String(signal.reason) : 'This operation was aborted',
  );
  err.name = 'AbortError';
  return err;
}

function isAbortName(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function isCallerAbort(err: unknown, userSignal?: AbortSignal, timeoutSignal?: AbortSignal): boolean {
  if (userSignal?.aborted) return true;
  return isAbortName(err) && !timeoutSignal?.aborted;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(createAbortError(signal));
  if (!signal) return new Promise<void>((resolve) => setTimeout(resolve, ms));
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(createAbortError(signal));
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

function isGrok47Model(model: string): boolean {
  const normalized = model.trim().toLowerCase();
  return normalized === 'grok-4.7' || normalized.startsWith('grok-4.7-');
}

export function resolveReasoningEffort(
  reasoning?: ReasoningConfig,
  reasoningEffort?: ReasoningEffort,
  model: string = DEFAULTS.model,
): ReasoningEffort | undefined {
  if (reasoning !== undefined && (typeof reasoning !== 'object' || reasoning === null || Array.isArray(reasoning))) {
    throw new Error('grok-loop-kit: reasoning must be an object with an optional effort field');
  }
  const effort = reasoning?.effort ?? reasoningEffort;
  if (effort === undefined) return undefined;
  const allowNone = !isGrok47Model(model);
  if (!BASE_REASONING_EFFORTS.has(effort) && !(allowNone && effort === 'none')) {
    const expected = allowNone
      ? 'none, low, medium, high, xhigh'
      : 'low, medium, high, xhigh';
    throw new Error(
      `grok-loop-kit: invalid reasoning effort "${String(effort)}" for model "${model}"; expected one of ${expected}`,
    );
  }
  return effort;
}

function assignDefined(
  target: Record<string, unknown>,
  source: Record<string, unknown>,
  skipKeys?: ReadonlySet<string>,
): void {
  for (const [k, v] of Object.entries(source)) {
    if (skipKeys?.has(k)) continue;
    if (v !== undefined) target[k] = v;
  }
}

function formatStreamError(label: string, ev: Record<string, unknown>): string {
  const response = ev.response as Record<string, unknown> | undefined;
  const errObj = (ev.error ?? response?.error) as Record<string, unknown> | string | undefined;
  const incomplete = response?.incomplete_details as Record<string, unknown> | undefined;
  const parts: string[] = [];
  if (typeof errObj === 'string' && errObj) {
    parts.push(errObj);
  } else if (errObj && typeof errObj === 'object') {
    if (typeof errObj.code === 'string' && errObj.code) parts.push(errObj.code);
    if (typeof errObj.message === 'string' && errObj.message) parts.push(errObj.message);
  }
  if (typeof ev.message === 'string' && ev.message && !parts.includes(ev.message)) {
    parts.push(ev.message);
  }
  if (typeof incomplete?.reason === 'string' && incomplete.reason) {
    parts.push(`reason=${incomplete.reason}`);
  }
  const detail = parts.length ? `: ${parts.join(' - ')}` : '';
  return `grok-loop-kit: SSE stream ${label}${detail}`;
}

/** Stateful SSE event reducer shared by GrokLoopClient and GrokLoopChatModel. */
export class StreamEventAccumulator {
  private readonly model: string;
  private readonly textParts: string[] = [];
  private readonly itemsByKey = new Map<string, Record<string, unknown>>();
  private readonly itemOrder: string[] = [];
  private final: RawCompletion | null = null;

  constructor(model: string) {
    this.model = model;
  }

  /** Consume one SSE event; returns any output text delta emitted by it. */
  handle(ev: Record<string, unknown>): string | null {
    const type = typeof ev.type === 'string' ? ev.type : '';
    if (type.endsWith('output_text.delta') && typeof ev.delta === 'string') {
      this.textParts.push(ev.delta);
      return ev.delta;
    }
    if (type === 'response.completed' && ev.response) {
      this.final = ev.response as RawCompletion;
      return null;
    }
    if (type === 'response.failed' || type === 'response.incomplete' || type === 'error') {
      throw new Error(formatStreamError(type, ev));
    }
    if (type === 'response.output_item.added' || type === 'response.output_item.done') {
      const item = ev.item as Record<string, unknown> | undefined;
      if (item && (item.type === 'function_call' || item.type === 'reasoning')) {
        const key = this.itemKey(ev, item);
        if (!this.itemsByKey.has(key)) this.itemOrder.push(key);
        this.itemsByKey.set(key, item);
      }
      return null;
    }
    if (type === 'response.function_call_arguments.delta' && typeof ev.delta === 'string') {
      const key = this.itemKey(ev);
      const existing = this.itemsByKey.get(key);
      if (existing && existing.type === 'function_call') {
        const prev = typeof existing.arguments === 'string' ? existing.arguments : '';
        this.itemsByKey.set(key, { ...existing, arguments: prev + ev.delta });
      }
    }
    return null;
  }

  toCompletion(): RawCompletion {
    if (this.final) return this.final;
    const output: RawCompletion['output'] = [];
    for (const key of this.itemOrder) {
      const item = this.itemsByKey.get(key);
      if (item) output.push(item as NonNullable<RawCompletion['output']>[number]);
    }
    if (this.textParts.length > 0 || output.length === 0) {
      output.push({
        type: 'message',
        role: 'assistant',
        content: [{ type: 'output_text', text: this.textParts.join('') }],
      });
    }
    return {
      object: 'response',
      status: 'completed',
      model: this.model,
      output,
      usage: {},
    };
  }

  private itemKey(ev: Record<string, unknown>, item?: Record<string, unknown>): string {
    if (typeof ev.output_index === 'number') return `idx:${ev.output_index}`;
    const id = item?.call_id ?? item?.id ?? ev.item_id;
    if (typeof id === 'string' && id) return `id:${id}`;
    return `seq:${this.itemOrder.length}`;
  }
}

function extractSseBlockData(block: string): string | null {
  const dataLines: string[] = [];
  for (const line of block.split('\n')) {
    if (line.startsWith('data:')) {
      const raw = line.slice(5);
      dataLines.push(raw.startsWith(' ') ? raw.slice(1) : raw);
    }
  }
  if (!dataLines.length) return null;
  const payload = dataLines.join('\n').trim();
  if (!payload || payload === '[DONE]') return null;
  return payload;
}

function normalizeSseChunk(raw: string, flush: boolean): string {
  const withCrlf = raw.replace(/\r\n/g, '\n');
  return flush ? withCrlf.replace(/\r/g, '\n') : withCrlf.replace(/\r(?!$)/g, '\n');
}

/**
 * A thin wrapper over xAI's Responses API that transparently applies
 * Grok 4.7 context compaction inside an agent loop.
 *
 * Each `sendMessage` appends the user turn, calls POST /v1/responses, and —
 * when the turn count hits a `compactEvery` boundary or accumulated tokens
 * exceed `compactAtTokens` — folds the running transcript into a compaction
 * item via POST /v1/responses/compact. The compaction item is spread back into
 * `input` VERBATIM on the next request, exactly as the xAI docs require.
 *
 * Tool-calling loops are supported: assistant output items (including
 * `function_call`s) are preserved verbatim in the transcript, and tool results
 * are submitted with `sendToolOutputs`.
 */
export class GrokLoopClient {
  readonly compactEvery: number;
  readonly compactAtTokens: number;
  readonly costPolicy: CostPolicy;
  readonly cliffTokens: number;
  readonly cliffMarginTokens: number;
  readonly model: string;
  readonly baseUrl: string;
  readonly maxRetries: number;
  readonly retryBaseMs: number;
  readonly reasoningEffort?: ReasoningEffort;

  /** Rolling transcript sent to the API. Reset to the compaction item on compaction. */
  messages: ResponsesInputItem[] = [];
  /** Total turns (model round-trips) processed over this client's lifetime. */
  turnCount = 0;
  /** Estimated CURRENT rendered-context size in tokens (reset to 0 on compaction). */
  accumulatedTokens = 0;
  /** Turns elapsed since the last compaction. */
  turnsSinceCompact = 0;
  /** Compactions performed over this client's lifetime. */
  totalCompactions = 0;
  /** Premature compactions skipped under `'cliff-aware'` mode. */
  skippedCompactions = 0;
  /** Cumulative estimate of context tokens removed by compaction. */
  estimatedTokensSaved = 0;

  private readonly apiKey: string;
  private readonly instructions?: string;
  private readonly headers: Record<string, string>;
  private readonly timeoutMs?: number;
  private readonly onCompact?: GrokLoopOptions['onCompact'];
  private readonly onCompactionSkip?: GrokLoopOptions['onCompactionSkip'];
  private readonly recallVerifier?: GrokLoopOptions['recallVerifier'];
  private readonly onRecallWarning?: GrokLoopOptions['onRecallWarning'];
  private readonly extraBody?: Record<string, unknown>;
  private readonly fetchImpl: typeof fetch;
  private readonly policy: ResolvedPolicyConfig;
  /** input_tokens reported by the most recent completion (context-size proxy). */
  private lastInputTokens = 0;
  /** Exponential moving average of observed compacted_record / pre_tokens ratio. */
  private observedCompactionRatio: number = POLICY_DEFAULTS.initialCompactionRatio;
  /** True when the next completion should run post-compaction recall verification. */
  private pendingRecallCheck = false;

  constructor(apiKey: string, opts: GrokLoopOptions = {}) {
    if (!apiKey) throw new Error('grok-loop-kit: apiKey is required');
    this.apiKey = apiKey;
    this.compactEvery = opts.compactEvery ?? DEFAULTS.compactEvery;
    this.compactAtTokens = opts.compactAtTokens ?? DEFAULTS.compactAtTokens;
    this.policy = resolvePolicyConfig(opts);
    this.costPolicy = this.policy.costPolicy;
    this.cliffTokens = this.policy.cliffTokens;
    this.cliffMarginTokens = this.policy.cliffMarginTokens;
    this.model = opts.model ?? DEFAULTS.model;
    this.baseUrl = (opts.baseUrl ?? DEFAULTS.baseUrl).replace(/\/$/, '');
    this.maxRetries = opts.maxRetries ?? DEFAULTS.maxRetries;
    this.retryBaseMs = opts.retryBaseMs ?? DEFAULTS.retryBaseMs;
    this.instructions = opts.instructions;
    this.headers = opts.headers ?? {};
    this.timeoutMs = opts.timeoutMs;
    this.onCompact = opts.onCompact;
    this.onCompactionSkip = opts.onCompactionSkip;
    this.recallVerifier = opts.recallVerifier;
    this.onRecallWarning = opts.onRecallWarning;
    this.extraBody = opts.extraBody;
    this.reasoningEffort = resolveReasoningEffort(opts.reasoning, opts.reasoningEffort, this.model);
    this.fetchImpl = opts.fetch ?? globalThis.fetch;
    if (typeof this.fetchImpl !== 'function') {
      throw new Error('grok-loop-kit: no fetch available; pass opts.fetch on older runtimes');
    }
    if (this.compactEvery < 1) throw new Error('grok-loop-kit: compactEvery must be >= 1');
  }

  /** Currently configured capped plaintext pinned invariants. */
  get pinnedInvariants(): readonly string[] {
    return this.policy.pinnedInvariants;
  }

  /** Replace the pinned-invariant ledger, enforcing strict item and character caps. */
  setPinnedInvariants(invariants: readonly string[]): void {
    this.policy.pinnedInvariants = normalizePinnedInvariants(
      invariants,
      this.policy.maxPinnedInvariants,
      this.policy.maxPinnedInvariantChars,
    );
    if (this.messages.length > 0) {
      this.messages = ensurePinnedLedger(this.messages, this.policy.pinnedInvariants);
    }
  }

  /**
   * Send a user message through the agent loop, auto-compacting when due.
   * Returns the raw Responses API completion with a `_grokLoopKit` field.
   */
  async sendMessage(
    userContent: string,
    tools?: Tool[],
    opts?: Omit<CallOptions, 'tools'>,
  ): Promise<CompletionWithMeta> {
    return this.executeTurn(
      [{ role: 'user', content: userContent }],
      1,
      tools,
      opts,
      () => this.postResponses(this.messages, tools, opts),
    );
  }

  /**
   * Submit the results of tool calls the model requested, continuing the loop.
   * Counts as a turn (and may trigger compaction) like any other model round-trip.
   */
  async sendToolOutputs(
    outputs: ToolOutput[],
    tools?: Tool[],
    opts?: Omit<CallOptions, 'tools'>,
  ): Promise<CompletionWithMeta> {
    const pendingItems: ResponsesInputItem[] = outputs.map((o) => ({
      type: 'function_call_output',
      call_id: o.call_id,
      output: o.output,
    }));
    return this.executeTurn(
      pendingItems,
      outputs.length,
      tools,
      opts,
      () => this.postResponses(this.messages, tools, opts),
    );
  }

  /** Clear all loop state (transcript and counters), keeping configuration. */
  reset(): void {
    this.messages = [];
    this.turnCount = 0;
    this.accumulatedTokens = 0;
    this.turnsSinceCompact = 0;
    this.totalCompactions = 0;
    this.skippedCompactions = 0;
    this.estimatedTokensSaved = 0;
    this.lastInputTokens = 0;
    this.observedCompactionRatio = POLICY_DEFAULTS.initialCompactionRatio;
    this.pendingRecallCheck = false;
  }

  /** Snapshot the loop state for persistence (JSON-serializable). */
  getState(): GrokLoopState {
    const state: GrokLoopState = {
      version: 1,
      messages: this.messages,
      turnCount: this.turnCount,
      accumulatedTokens: this.accumulatedTokens,
      turnsSinceCompact: this.turnsSinceCompact,
      totalCompactions: this.totalCompactions,
      estimatedTokensSaved: this.estimatedTokensSaved,
      lastInputTokens: this.lastInputTokens,
    };
    if (this.skippedCompactions > 0) state.skippedCompactions = this.skippedCompactions;
    if (this.observedCompactionRatio !== POLICY_DEFAULTS.initialCompactionRatio) {
      state.observedCompactionRatio = this.observedCompactionRatio;
    }
    if (this.policy.pinnedInvariants.length > 0) {
      state.pinnedInvariants = [...this.policy.pinnedInvariants];
    }
    if (this.pendingRecallCheck) state.pendingRecallCheck = true;
    return state;
  }

  /** Restore loop state produced by `getState()` (e.g. to resume a conversation). */
  loadState(state: GrokLoopState): void {
    if (state.version !== 1) throw new Error(`grok-loop-kit: unsupported state version ${state.version}`);
    if (state.pinnedInvariants !== undefined) {
      this.policy.pinnedInvariants = normalizePinnedInvariants(
        state.pinnedInvariants,
        this.policy.maxPinnedInvariants,
        this.policy.maxPinnedInvariantChars,
      );
    }
    this.messages = state.messages ?? [];
    this.turnCount = state.turnCount ?? 0;
    this.accumulatedTokens = state.accumulatedTokens ?? 0;
    this.turnsSinceCompact = state.turnsSinceCompact ?? 0;
    this.totalCompactions = state.totalCompactions ?? 0;
    this.skippedCompactions = state.skippedCompactions ?? 0;
    this.estimatedTokensSaved = state.estimatedTokensSaved ?? 0;
    this.lastInputTokens = state.lastInputTokens ?? 0;
    if (
      typeof state.observedCompactionRatio === 'number' &&
      Number.isFinite(state.observedCompactionRatio) &&
      state.observedCompactionRatio > 0 &&
      state.observedCompactionRatio <= 1
    ) {
      this.observedCompactionRatio = state.observedCompactionRatio;
    } else {
      this.observedCompactionRatio = POLICY_DEFAULTS.initialCompactionRatio;
    }
    this.pendingRecallCheck = Boolean(state.pendingRecallCheck);
  }

  /**
   * Stateless one-shot: run a completion against arbitrary `input` items without
   * touching this client's transcript. Used by the LangChain adapter. Honors
   * retries, timeout, headers, instructions, and extraBody.
   */
  async createResponse(input: ResponsesInputItem[], opts: CallOptions = {}): Promise<RawCompletion> {
    return this.postResponses(input, opts.tools, opts);
  }

  /** Stateless one-shot: compact arbitrary `input` items (no transcript mutation). */
  async compactInput(input: ResponsesInputItem[], opts: PerCall = {}): Promise<RawCompaction> {
    return this.postCompact(input, opts);
  }

  /** Extract the tool calls (`function_call` items) from a completion's output. */
  getToolCalls(completion: RawCompletion): FunctionCallItem[] {
    return (completion.output ?? []).filter(
      (i): i is FunctionCallItem => i.type === 'function_call',
    );
  }

  /** Force a compaction of the current transcript right now. */
  async compact(): Promise<RawCompaction> {
    return this.compactSegment(this.messages, [], 'manual');
  }

  /**
   * Stateless SSE stream: yield parsed Responses API SSE event objects as they
   * arrive without mutating this client's transcript. Used by the LangChain adapter.
   */
  async *streamEvents(
    input: ResponsesInputItem[],
    opts: CallOptions = {},
  ): AsyncGenerator<Record<string, unknown>> {
    resolveReasoningEffort(opts.reasoning, opts.reasoningEffort, this.model);
    if (opts.signal?.aborted) throw createAbortError(opts.signal);
    const body = this.buildResponsesBody(input, opts.tools, opts, true);
    const { signal, cleanup } = this.buildSignal(opts.signal);
    let res: Response;
    try {
      res = await this.fetchImpl(`${this.baseUrl}/responses`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          accept: 'text/event-stream',
          authorization: `Bearer ${this.apiKey}`,
          ...this.headers,
        },
        body: JSON.stringify(body),
        signal,
      });
    } catch (err) {
      cleanup();
      throw err;
    }

    if (!res.ok || !res.body) {
      cleanup();
      const text = res.body ? await res.text().catch(() => '') : '';
      throw new Error(`grok-loop-kit: POST /responses (stream) failed ${res.status}: ${text.slice(0, 500)}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finished = false;

    const parseBlock = (block: string): Record<string, unknown> | null => {
      const payload = extractSseBlockData(block);
      if (!payload) return null;
      try {
        const parsed = JSON.parse(payload);
        return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
      } catch {
        return null;
      }
    };

    try {
      for (;;) {
        if (opts.signal?.aborted) throw createAbortError(opts.signal);
        const { done, value } = await reader.read();
        if (done) {
          finished = true;
          break;
        }
        buffer = normalizeSseChunk(buffer + decoder.decode(value, { stream: true }), false);
        const blocks = buffer.split('\n\n');
        buffer = blocks.pop() ?? '';
        for (const block of blocks) {
          const ev = parseBlock(block);
          if (ev) yield ev;
        }
      }
      buffer = normalizeSseChunk(buffer + decoder.decode(), true);
      for (const block of buffer.split('\n\n')) {
        const ev = parseBlock(block);
        if (ev) yield ev;
      }
    } finally {
      cleanup();
      if (!finished) void reader.cancel().catch(() => {});
    }
  }

  /**
   * Stream a user message: tokens are delivered to `onToken` as they arrive,
   * and the resolved value is the final completion (with `_grokLoopKit`), after
   * the same transcript/compaction bookkeeping as `sendMessage`.
   */
  async streamMessage(
    userContent: string,
    opts: CallOptions & { onToken?: (delta: string) => void } = {},
  ): Promise<CompletionWithMeta> {
    const perCall: PerCall = {
      signal: opts.signal,
      reasoning: opts.reasoning,
      reasoningEffort: opts.reasoningEffort,
      extraBody: opts.extraBody,
    };
    return this.executeTurn(
      [{ role: 'user', content: userContent }],
      1,
      opts.tools,
      perCall,
      () => this.streamResponses(this.messages, opts.tools, opts.onToken, perCall),
    );
  }

  private captureSnapshot(): TurnSnapshot {
    return {
      messages: this.messages.slice(),
      turnCount: this.turnCount,
      accumulatedTokens: this.accumulatedTokens,
      turnsSinceCompact: this.turnsSinceCompact,
      totalCompactions: this.totalCompactions,
      skippedCompactions: this.skippedCompactions,
      estimatedTokensSaved: this.estimatedTokensSaved,
      lastInputTokens: this.lastInputTokens,
      observedCompactionRatio: this.observedCompactionRatio,
      pendingRecallCheck: this.pendingRecallCheck,
    };
  }

  private restoreSnapshot(snap: TurnSnapshot): void {
    this.messages = snap.messages;
    this.turnCount = snap.turnCount;
    this.accumulatedTokens = snap.accumulatedTokens;
    this.turnsSinceCompact = snap.turnsSinceCompact;
    this.totalCompactions = snap.totalCompactions;
    this.skippedCompactions = snap.skippedCompactions;
    this.estimatedTokensSaved = snap.estimatedTokensSaved;
    this.lastInputTokens = snap.lastInputTokens;
    this.observedCompactionRatio = snap.observedCompactionRatio;
    this.pendingRecallCheck = snap.pendingRecallCheck;
  }

  /** Transactional turn wrapper shared by sendMessage, sendToolOutputs, and streamMessage. */
  private async executeTurn(
    pendingItems: ResponsesInputItem[],
    pendingCount: number,
    tools: Tool[] | undefined,
    perCall: PerCall | undefined,
    executeRequest: () => Promise<RawCompletion>,
  ): Promise<CompletionWithMeta> {
    resolveReasoningEffort(perCall?.reasoning, perCall?.reasoningEffort, this.model);
    const snapshot = this.captureSnapshot();
    try {
      this.messages.push(...pendingItems);
      const preflightCompacted = await this.prepareTurn(pendingCount, tools, perCall);
      const completion = await executeRequest();
      return await this.finalizeTurn(completion, preflightCompacted, tools, perCall);
    } catch (err) {
      this.restoreSnapshot(snapshot);
      throw err;
    }
  }

  /** Shared pre-flight setup: advance counters, inject ledger, guard 200k cliff. */
  private async prepareTurn(
    pendingCount: number,
    tools?: Tool[],
    perCall?: PerCall,
  ): Promise<boolean> {
    this.turnCount += 1;
    this.turnsSinceCompact += 1;
    if (this.policy.pinnedInvariants.length > 0) {
      this.messages = ensurePinnedLedger(this.messages, this.policy.pinnedInvariants);
    }

    const result = await runPreFlightCliffGuard({
      policy: this.policy,
      messages: this.messages,
      pendingCount,
      accumulatedTokens: this.accumulatedTokens,
      observedCompactionRatio: this.observedCompactionRatio,
      instructions: this.instructions,
      tools,
      compactSegment: async (toCompact, tail, projectedInputTokens) => {
        await this.compactSegment(toCompact, tail, 'cliff-preflight', projectedInputTokens, perCall);
        return { messages: this.messages, accumulatedTokens: this.accumulatedTokens };
      },
    });
    return result.compacted;
  }

  /** Shared compaction execution used by manual, post-turn, and pre-flight paths. */
  private async compactSegment(
    toCompact: ResponsesInputItem[],
    tail: ResponsesInputItem[],
    reason: CompactionReason,
    projectedInputTokens?: number,
    perCall?: PerCall,
  ): Promise<RawCompaction> {
    const compaction = await this.postCompact(toCompact, perCall);
    const fallbackPre = tail.length === 0 ? this.lastInputTokens : estimateInputTokens(toCompact);
    const nextCompactions = this.totalCompactions + 1;
    const outcome = applyCompactionOutcome({
      compaction,
      toCompact,
      tail,
      fallbackPreTokens: fallbackPre,
      observedCompactionRatio: this.observedCompactionRatio,
      policy: this.policy,
      atTurn: this.turnCount,
      totalCompactions: nextCompactions,
      buildTranscript: buildCompactedTranscript,
    });

    this.estimatedTokensSaved += outcome.tokensSaved;
    this.observedCompactionRatio = outcome.observedCompactionRatio;
    this.messages = outcome.messages;
    this.accumulatedTokens = tail.length
      ? outcome.compactedRecordTokens + estimateInputTokens(tail)
      : 0;
    this.turnsSinceCompact = 0;
    this.totalCompactions = nextCompactions;

    if (this.policy.pinnedInvariants.length > 0) {
      this.pendingRecallCheck = true;
      if (outcome.recallWarning) this.onRecallWarning?.(outcome.recallWarning);
    }

    this.onCompact?.({
      totalCompactions: this.totalCompactions,
      estimatedTokensSaved: this.estimatedTokensSaved,
      droppedMessageCount: outcome.droppedMessageCount,
      atTurn: this.turnCount,
      compaction,
      reason,
      ...(projectedInputTokens !== undefined ? { projectedInputTokens } : {}),
    });
    return compaction;
  }

  /** Shared post-completion bookkeeping: preserve output, tally tokens, compact. */
  private async finalizeTurn(
    completion: RawCompletion,
    preflightCompacted = false,
    tools?: Tool[],
    perCall?: PerCall,
  ): Promise<CompletionWithMeta> {
    // Preserve ALL output items verbatim (messages, reasoning, function_calls)
    // so tool-calling continuations reference the right call ids.
    if (Array.isArray(completion.output) && completion.output.length) {
      this.messages.push(...completion.output);
    }

    // `accumulatedTokens` tracks the CURRENT rendered context size — the tokens
    // the next request would send — not a running sum. This matches xAI's
    // guidance to compact "whenever your bookkeeping shows the rendered context
    // above a threshold", and resets naturally when compaction shrinks context.
    const inTok = completion.usage?.input_tokens;
    if (typeof inTok === 'number') {
      this.lastInputTokens = inTok;
      this.accumulatedTokens = inTok + (completion.usage?.output_tokens ?? 0);
    }

    if (this.pendingRecallCheck) {
      this.pendingRecallCheck = false;
      const warning = checkPostCompactionReplyRecall({
        replyText: extractAssistantText(completion),
        completion,
        invariants: this.policy.pinnedInvariants,
        mode: this.policy.recallCheckMode,
        verifier: this.recallVerifier,
        atTurn: this.turnCount,
        totalCompactions: this.totalCompactions,
      });
      if (warning) this.onRecallWarning?.(warning);
    }

    const currentTokens =
      this.policy.costPolicy === 'cliff-aware' && this.accumulatedTokens === 0
        ? estimateInputTokens(this.messages, this.instructions, tools)
        : this.accumulatedTokens;

    const skipSameTurnAfterPreflight =
      preflightCompacted &&
      this.policy.costPolicy === 'cliff-aware' &&
      currentTokens < this.policy.cliffThreshold;

    if (!skipSameTurnAfterPreflight) {
      const decision = evaluatePostTurnCompaction({
        policy: this.policy,
        turnCount: this.turnCount,
        compactEvery: this.compactEvery,
        compactAtTokens: this.compactAtTokens,
        currentTokens,
        observedCompactionRatio: this.observedCompactionRatio,
      });
      if (decision.action === 'compact') {
        await this.compactSegment(
          this.messages,
          [],
          decision.reason ?? 'schedule',
          undefined,
          perCall,
        );
      } else if (decision.action === 'skip' && decision.skipReason) {
        this.skippedCompactions += 1;
        this.onCompactionSkip?.({
          atTurn: this.turnCount,
          currentTokens,
          projectedRemainingSavings: decision.projectedRemainingSavings,
          compactionCost: decision.compactionCost,
          remainingTurns: decision.remainingTurns,
          reason: decision.skipReason,
        });
      }
    }

    return {
      ...completion,
      _grokLoopKit: {
        turnsSinceCompact: this.turnsSinceCompact,
        estimatedTokensSaved: this.estimatedTokensSaved,
        totalCompactions: this.totalCompactions,
      },
    };
  }

  private buildResponsesBody(
    input: ResponsesInputItem[],
    tools?: Tool[],
    perCall?: PerCall,
    stream = false,
  ): Record<string, unknown> {
    const body: Record<string, unknown> = { model: this.model, input: input.slice() };
    if (this.instructions) body.instructions = this.instructions;
    if (tools && tools.length) body.tools = tools;
    if (this.reasoningEffort) body.reasoning = { effort: this.reasoningEffort };
    if (this.extraBody) assignDefined(body, this.extraBody, PROTECTED_BODY_KEYS);
    const callEffort = resolveReasoningEffort(perCall?.reasoning, perCall?.reasoningEffort, this.model);
    if (callEffort) body.reasoning = { effort: callEffort };
    if (perCall?.extraBody) assignDefined(body, perCall.extraBody, PROTECTED_BODY_KEYS);
    if (stream) body.stream = true;
    return body;
  }

  private async postResponses(
    input: ResponsesInputItem[],
    tools?: Tool[],
    perCall?: PerCall,
  ): Promise<RawCompletion> {
    return this.post<RawCompletion>('/responses', this.buildResponsesBody(input, tools, perCall), perCall);
  }

  private async postCompact(input: ResponsesInputItem[], perCall?: PerCall): Promise<RawCompaction> {
    return this.post<RawCompaction>('/responses/compact', { model: this.model, input }, perCall);
  }

  /**
   * POST /responses with `stream: true`, parse the SSE event stream, forward
   * text deltas to `onToken`, and resolve the assembled final completion.
   */
  private async streamResponses(
    input: ResponsesInputItem[],
    tools: Tool[] | undefined,
    onToken?: (delta: string) => void,
    perCall?: PerCall,
  ): Promise<RawCompletion> {
    const acc = new StreamEventAccumulator(this.model);
    for await (const ev of this.streamEvents(input, { ...perCall, tools })) {
      const delta = acc.handle(ev);
      if (delta !== null) onToken?.(delta);
    }
    return acc.toCompletion();
  }

  private async post<T>(path: string, body: unknown, perCall?: PerCall): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const payload = JSON.stringify(body);
    let lastErr: unknown;

    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      if (perCall?.signal?.aborted) throw createAbortError(perCall.signal);
      const { signal, timeoutSignal, cleanup } = this.buildSignal(perCall?.signal);
      try {
        const res = await this.fetchImpl(url, {
          method: 'POST',
          headers: {
            'content-type': 'application/json',
            authorization: `Bearer ${this.apiKey}`,
            ...this.headers,
          },
          body: payload,
          signal,
        });
        if (res.ok) return (await res.json()) as T;

        // Retry transient statuses; surface everything else immediately.
        if (RETRYABLE_STATUS.has(res.status) && attempt < this.maxRetries) {
          const delayMs = this.backoffMs(attempt, res.headers.get('retry-after'));
          cleanup();
          await sleep(delayMs, perCall?.signal);
          continue;
        }
        const text = await res.text().catch(() => '');
        throw new Error(`grok-loop-kit: POST ${path} failed ${res.status}: ${text.slice(0, 500)}`);
      } catch (err) {
        lastErr = err;
        if (isCallerAbort(err, perCall?.signal, timeoutSignal)) throw err;
        const isHttpError = err instanceof Error && err.message.startsWith('grok-loop-kit: POST');
        if (isHttpError || attempt >= this.maxRetries) throw err;
        cleanup();
        await sleep(this.backoffMs(attempt, null), perCall?.signal);
      } finally {
        cleanup();
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  }

  /** Combine the client timeout with an optional per-call abort signal. */
  private buildSignal(userSignal?: AbortSignal): {
    signal?: AbortSignal;
    timeoutSignal?: AbortSignal;
    cleanup: () => void;
  } {
    if (!this.timeoutMs) {
      return { signal: userSignal, cleanup: () => {} };
    }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      const err = new Error(`grok-loop-kit: request timed out after ${this.timeoutMs}ms`);
      err.name = 'TimeoutError';
      controller.abort(err);
    }, this.timeoutMs);
    const timeoutSignal = controller.signal;
    const cleanup = () => clearTimeout(timer);
    if (userSignal) {
      const anyFn = (AbortSignal as { any?: (s: AbortSignal[]) => AbortSignal }).any;
      return {
        signal: anyFn ? anyFn([timeoutSignal, userSignal]) : userSignal,
        timeoutSignal,
        cleanup,
      };
    }
    return { signal: timeoutSignal, timeoutSignal, cleanup };
  }

  /** Exponential backoff, honoring numeric-seconds or HTTP-date Retry-After headers. */
  private backoffMs(attempt: number, retryAfter: string | null): number {
    if (retryAfter) {
      const trimmed = retryAfter.trim();
      if (trimmed) {
        const secs = Number(trimmed);
        if (Number.isFinite(secs)) return Math.max(0, secs * 1000);
        const dateMs = Date.parse(trimmed);
        if (Number.isFinite(dateMs)) return Math.max(0, dateMs - Date.now());
      }
    }
    return this.retryBaseMs * 2 ** attempt;
  }
}

/**
 * Pull the assistant's text out of a Responses API completion. Handles
 * `output_text` parts and `refusal` parts; ignores reasoning/other item types.
 */
export function extractAssistantText(completion: RawCompletion): string {
  const parts: string[] = [];
  for (const item of completion.output ?? []) {
    if (item.type !== 'message') continue;
    for (const c of item.content ?? []) {
      if (typeof c.text === 'string') parts.push(c.text);
      else if (c.type === 'refusal' && typeof c.refusal === 'string') parts.push(c.refusal);
    }
  }
  return parts.join('');
}

/**
 * Pull the compacted text out of a compaction reply. The real API returns an
 * array of items with `encrypted_content`; mocks/gateways may return a string.
 */
export function extractCompactionText(compaction: RawCompaction): string {
  const out = compaction.output;
  if (typeof out === 'string') return out;
  if (Array.isArray(out)) {
    const parts: string[] = [];
    for (const item of out) {
      if (typeof item.encrypted_content === 'string') parts.push(item.encrypted_content);
      for (const c of item.content ?? []) {
        if (typeof c.text === 'string') parts.push(c.text);
      }
    }
    if (parts.length) return parts.join('');
  }
  return '[COMPACTED]';
}

/**
 * Build the post-compaction transcript. Per xAI docs, compaction `output` items
 * are spread back into `input` verbatim (each `{type:'compaction', id,
 * encrypted_content}`). Gateways/mocks that return a plain string become a
 * single user message carrying that string.
 */
export function buildCompactedTranscript(compaction: RawCompaction): ResponsesInputItem[] {
  const out = compaction.output;
  if (Array.isArray(out) && out.length) {
    return out.map((item) => item as unknown as CompactionItem);
  }
  const text = typeof out === 'string' ? out : extractCompactionText(compaction);
  return [{ role: 'user', content: text }];
}
