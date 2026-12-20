import {
  BaseChatModel,
  type BaseChatModelParams,
  type BaseChatModelCallOptions,
  type BindToolsInput,
} from '@langchain/core/language_models/chat_models';
import { AIMessage, type BaseMessage, type ToolMessage } from '@langchain/core/messages';
import type { ChatResult } from '@langchain/core/outputs';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import { convertToOpenAITool } from '@langchain/core/utils/function_calling';
import type { Runnable } from '@langchain/core/runnables';
import type { BaseLanguageModelInput } from '@langchain/core/language_models/base';
import type { AIMessageChunk } from '@langchain/core/messages';

import {
  GrokLoopClient,
  buildCompactedTranscript,
  extractAssistantText,
  resolveReasoningEffort,
} from './client.js';
import {
  POLICY_DEFAULTS,
  applyCompactionOutcome,
  checkPostCompactionReplyRecall,
  ensurePinnedLedger,
  estimateInputTokens,
  evaluatePostTurnCompaction,
  resolvePolicyConfig,
  runPreFlightCliffGuard,
  splitPreFlightCompaction,
  type ResolvedPolicyConfig,
} from './policy.js';
import type {
  CompactionReason,
  CostPolicy,
  GrokLoopKitMeta,
  GrokLoopOptions,
  ReasoningConfig,
  ReasoningEffort,
  ResponsesInputItem,
  Tool,
} from './types.js';

/** Call options for GrokLoopChatModel (adds `tools` and `reasoning` to the base options). */
export interface GrokLoopCallOptions extends BaseChatModelCallOptions {
  tools?: Tool[];
  reasoning?: ReasoningConfig;
  reasoningEffort?: ReasoningEffort;
  extraBody?: Record<string, unknown>;
}

export interface GrokLoopChatModelFields extends BaseChatModelParams {
  /** xAI API key. Falls back to XAI_API_KEY / GROK_API_KEY. */
  apiKey?: string;
  /** Model id (default 'grok-4.7'). */
  model?: string;
  /** Default reasoning config sent on `/v1/responses` calls. */
  reasoning?: ReasoningConfig;
  /** Shorthand for `reasoning: { effort }`. */
  reasoningEffort?: ReasoningEffort;
  /** grok-loop-kit compaction options (compactEvery, compactAtTokens, baseUrl, ...). */
  grokLoop?: GrokLoopOptions;
}

/**
 * A LangChain chat model that runs completions through xAI's Responses API with
 * automatic Grok 4.7 context compaction. Drop it into a LangGraph agent (e.g.
 * `createReactAgent`) and long runs stay within the context window.
 *
 * It extends `BaseChatModel` (not `ChatOpenAI`) so `withConfig`/`bindTools`
 * preserve this model and route through our `_generate` — we never touch the
 * OpenAI SDK. The model is invoked with the full message history each turn (the
 * LangChain contract); it maps that history to Responses API items, compacts it
 * when long or over the token budget, then generates. `function_call`s are parsed
 * back onto the returned AIMessage's `tool_calls`, so tool-using agents work.
 */
export class GrokLoopChatModel extends BaseChatModel<GrokLoopCallOptions> {
  readonly engine: GrokLoopClient;
  readonly compactEvery: number;
  readonly compactAtTokens: number;
  readonly costPolicy: CostPolicy;

  /** Compactions performed across generations of this model instance. */
  totalCompactions = 0;
  /** Premature compactions skipped under `'cliff-aware'` mode. */
  skippedCompactions = 0;
  /** Cumulative estimate of context tokens removed by compaction. */
  estimatedTokensSaved = 0;
  /** Bookkeeping from the most recent generation. */
  lastMeta: GrokLoopKitMeta | null = null;

  private genCount = 0;
  private turnsSinceCompact = 0;
  private observedCompactionRatio: number = POLICY_DEFAULTS.initialCompactionRatio;
  private readonly policy: ResolvedPolicyConfig;
  private readonly instructions?: string;
  private readonly onCompact?: GrokLoopOptions['onCompact'];
  private readonly onCompactionSkip?: GrokLoopOptions['onCompactionSkip'];
  private readonly recallVerifier?: GrokLoopOptions['recallVerifier'];
  private readonly onRecallWarning?: GrokLoopOptions['onRecallWarning'];
  private boundTools?: Tool[];

  constructor(fields: GrokLoopChatModelFields = {}) {
    super(fields);
    const apiKey =
      fields.apiKey ?? process.env.XAI_API_KEY ?? process.env.GROK_API_KEY ?? '';
    const grokOpts = fields.grokLoop ?? {};
    const baseUrl = grokOpts.baseUrl ?? 'https://api.x.ai/v1';
    const model = grokOpts.model ?? fields.model ?? 'grok-4.7';
    const effort =
      grokOpts.reasoning?.effort ??
      grokOpts.reasoningEffort ??
      fields.reasoning?.effort ??
      fields.reasoningEffort;

    this.policy = resolvePolicyConfig(grokOpts);
    this.costPolicy = this.policy.costPolicy;
    this.instructions = grokOpts.instructions;
    this.engine = new GrokLoopClient(apiKey || 'grok-loop-kit-placeholder', {
      ...grokOpts,
      baseUrl,
      model,
      reasoning: effort ? { effort } : grokOpts.reasoning ?? fields.reasoning,
      reasoningEffort: effort,
    });
    this.compactEvery = grokOpts.compactEvery ?? 8;
    this.compactAtTokens = grokOpts.compactAtTokens ?? 8000;
    this.onCompact = grokOpts.onCompact;
    this.onCompactionSkip = grokOpts.onCompactionSkip;
    this.recallVerifier = grokOpts.recallVerifier;
    this.onRecallWarning = grokOpts.onRecallWarning;
  }

  override _llmType(): string {
    return 'grok-loop-kit';
  }

  /** Bind tools (LangChain tool objects or JSON schemas) for subsequent calls. */
  override bindTools(
    tools: BindToolsInput[],
    kwargs?: Partial<GrokLoopCallOptions>,
  ): Runnable<BaseLanguageModelInput, AIMessageChunk, GrokLoopCallOptions> {
    this.boundTools = tools.map((t) => toXaiTool(t));
    // A RunnableBinding around THIS model — invoking it routes through _generate,
    // which reads boundTools. (BaseChatModel.withConfig preserves the instance.)
    return this.withConfig(kwargs ?? {});
  }

  private async runCompaction(
    toCompact: ResponsesInputItem[],
    tail: ResponsesInputItem[],
    reason: CompactionReason,
    signal?: AbortSignal,
    projectedInputTokens?: number,
  ): Promise<{ messages: ResponsesInputItem[]; accumulatedTokens: number }> {
    const compaction = await this.engine.compactInput(toCompact, { signal });
    const nextCompactions = this.totalCompactions + 1;
    const outcome = applyCompactionOutcome({
      compaction,
      toCompact,
      tail,
      fallbackPreTokens: estimateInputTokens(toCompact),
      observedCompactionRatio: this.observedCompactionRatio,
      policy: this.policy,
      atTurn: this.genCount,
      totalCompactions: nextCompactions,
      buildTranscript: buildCompactedTranscript,
    });

    this.estimatedTokensSaved += outcome.tokensSaved;
    this.observedCompactionRatio = outcome.observedCompactionRatio;
    this.totalCompactions = nextCompactions;
    this.turnsSinceCompact = 0;
    if (outcome.recallWarning) this.onRecallWarning?.(outcome.recallWarning);

    this.onCompact?.({
      totalCompactions: this.totalCompactions,
      estimatedTokensSaved: this.estimatedTokensSaved,
      droppedMessageCount: outcome.droppedMessageCount,
      atTurn: this.genCount,
      compaction,
      reason,
      ...(projectedInputTokens !== undefined ? { projectedInputTokens } : {}),
    });
    const accumulatedTokens = tail.length
      ? outcome.compactedRecordTokens + estimateInputTokens(tail)
      : outcome.compactedRecordTokens;
    return { messages: outcome.messages, accumulatedTokens };
  }

  override async _generate(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    resolveReasoningEffort(options?.reasoning, options?.reasoningEffort);
    this.genCount += 1;
    this.turnsSinceCompact += 1;
    const tools = options?.tools?.map(maybeXai) ?? this.boundTools;
    let input = messages.flatMap(messageToInput);
    if (this.policy.pinnedInvariants.length > 0) {
      input = ensurePinnedLedger(input, this.policy.pinnedInvariants);
    }

    let compactedThisTurn = false;
    if (this.policy.costPolicy === 'cliff-aware') {
      const pre = await runPreFlightCliffGuard({
        policy: this.policy,
        messages: input,
        pendingCount: 1,
        accumulatedTokens: 0,
        observedCompactionRatio: this.observedCompactionRatio,
        instructions: this.instructions,
        tools,
        compactSegment: (toCompact, tail, projectedInputTokens) =>
          this.runCompaction(toCompact, tail, 'cliff-preflight', options?.signal, projectedInputTokens),
      });
      if (pre.compacted) {
        compactedThisTurn = true;
        input = pre.messages;
      } else if (input.length > 1) {
        const currentTokens = estimateInputTokens(input, this.instructions, tools);
        const decision = evaluatePostTurnCompaction({
          policy: this.policy,
          turnCount: this.genCount,
          compactEvery: this.compactEvery,
          compactAtTokens: this.compactAtTokens,
          currentTokens,
          observedCompactionRatio: this.observedCompactionRatio,
        });
        if (decision.action === 'compact') {
          const { head, tail } = splitPreFlightCompaction(input, 1);
          if (head.length > 0) {
            compactedThisTurn = true;
            input = (
              await this.runCompaction(head, tail, decision.reason ?? 'schedule', options?.signal)
            ).messages;
          }
        } else if (decision.action === 'skip' && decision.skipReason) {
          this.skippedCompactions += 1;
          this.onCompactionSkip?.({
            atTurn: this.genCount,
            currentTokens,
            projectedRemainingSavings: decision.projectedRemainingSavings,
            compactionCost: decision.compactionCost,
            remainingTurns: decision.remainingTurns,
            reason: decision.skipReason,
          });
        }
      }
    } else {
      // Legacy 'fixed' policy: compact incoming history on schedule or over token budget.
      const overBudget = estimateInputTokens(input) > this.compactAtTokens;
      const onSchedule = this.genCount % this.compactEvery === 0;
      if (input.length > 1 && (onSchedule || overBudget)) {
        compactedThisTurn = true;
        input = (
          await this.runCompaction(
            input.slice(0, -1),
            input.slice(-1),
            overBudget && !onSchedule ? 'budget' : 'schedule',
            options?.signal,
          )
        ).messages;
      }
    }

    const completion = await this.engine.createResponse(input, {
      tools,
      signal: options?.signal,
      reasoning: options?.reasoning,
      reasoningEffort: options?.reasoningEffort,
      extraBody: options?.extraBody,
    });

    const text = extractAssistantText(completion);
    if (compactedThisTurn && this.policy.pinnedInvariants.length > 0) {
      const warning = checkPostCompactionReplyRecall({
        replyText: text,
        completion,
        invariants: this.policy.pinnedInvariants,
        mode: this.policy.recallCheckMode,
        verifier: this.recallVerifier,
        atTurn: this.genCount,
        totalCompactions: this.totalCompactions,
      });
      if (warning) this.onRecallWarning?.(warning);
    }

    const reasoningItems = (completion.output ?? []).filter((item) => item.type === 'reasoning');
    const toolCalls = this.engine.getToolCalls(completion).map((c) => ({
      id: c.call_id ?? c.id ?? '',
      name: c.name ?? '',
      args: safeJson(c.arguments),
      type: 'tool_call' as const,
    }));

    this.lastMeta = {
      turnsSinceCompact: this.turnsSinceCompact,
      estimatedTokensSaved: this.estimatedTokensSaved,
      totalCompactions: this.totalCompactions,
    };

    const message = new AIMessage({
      content: text,
      tool_calls: toolCalls,
      ...(reasoningItems.length ? { additional_kwargs: { _grokReasoning: reasoningItems } } : {}),
      response_metadata: { _grokLoopKit: this.lastMeta, usage: completion.usage },
      usage_metadata: {
        input_tokens: completion.usage?.input_tokens ?? 0,
        output_tokens: completion.usage?.output_tokens ?? 0,
        total_tokens: completion.usage?.total_tokens ?? 0,
      },
    });

    await runManager?.handleLLMNewToken(text);

    return {
      generations: [{ text, message }],
      llmOutput: {
        tokenUsage: {
          promptTokens: completion.usage?.input_tokens,
          completionTokens: completion.usage?.output_tokens,
          totalTokens: completion.usage?.total_tokens,
        },
        _grokLoopKit: this.lastMeta,
      },
    };
  }
}

/** Map one LangChain message to zero or more Responses API input items. */
function messageToInput(msg: BaseMessage): ResponsesInputItem[] {
  const type = msg.getType();
  if (type === 'system') return [{ role: 'system', content: messageToText(msg) }];
  if (type === 'tool') {
    return [
      {
        type: 'function_call_output',
        call_id: (msg as ToolMessage).tool_call_id,
        output: messageToText(msg),
      },
    ];
  }
  if (type === 'ai') {
    const ai = msg as AIMessage;
    const items: ResponsesInputItem[] = [];
    const rawReasoning = (ai.additional_kwargs as Record<string, unknown> | undefined)?._grokReasoning;
    if (Array.isArray(rawReasoning)) {
      for (const r of rawReasoning) {
        if (r && typeof r === 'object') items.push(r as ResponsesInputItem);
      }
    }
    const text = messageToText(msg);
    if (text) items.push({ role: 'assistant', content: text });
    for (const tc of ai.tool_calls ?? []) {
      items.push({
        type: 'function_call',
        call_id: tc.id ?? '',
        name: tc.name,
        arguments: JSON.stringify(tc.args ?? {}),
      });
    }
    return items.length ? items : [{ role: 'assistant', content: '' }];
  }
  // Human and everything else.
  return [{ role: 'user', content: messageToText(msg) }];
}

/** Flatten a LangChain message's content down to plain text. */
function messageToText(msg: BaseMessage): string {
  const c = msg.content;
  if (typeof c === 'string') return c;
  if (Array.isArray(c)) {
    return c
      .map((part) =>
        typeof part === 'string' ? part : 'text' in part && typeof part.text === 'string' ? part.text : '',
      )
      .join('');
  }
  return '';
}

/** Convert a LangChain/JSON-schema tool to xAI's flat function-tool shape. */
function toXaiTool(tool: BindToolsInput): Tool {
  const openai = convertToOpenAITool(tool as Parameters<typeof convertToOpenAITool>[0]);
  return flattenOpenAiTool(openai);
}

/** Accept a tool already in xAI/OpenAI shape and normalize to xAI flat shape. */
function maybeXai(tool: Tool): Tool {
  if (tool && typeof tool === 'object' && 'function' in tool) return flattenOpenAiTool(tool);
  return tool;
}

function flattenOpenAiTool(tool: unknown): Tool {
  const t = tool as {
    type?: string;
    function?: { name?: string; description?: string; parameters?: unknown; strict?: boolean };
  };
  if (t.function) {
    const out: Tool = {
      type: 'function',
      name: t.function.name,
      description: t.function.description,
      parameters: t.function.parameters,
    };
    if (t.function.strict !== undefined) out.strict = t.function.strict;
    return out;
  }
  return t as Tool;
}

function safeJson(s: string | undefined): Record<string, unknown> {
  if (!s) return {};
  try {
    const v = JSON.parse(s);
    return v && typeof v === 'object' ? (v as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}
