# Changelog

## 1.4.0 - 2027-01-01

Hardens SSE streaming, caller abort cancellation, transactional turn rollback, and LangChain/LangGraph adapter parity across both TypeScript and Python.

- **AbortSignal & retry correctness (`src/client.ts`, `python/grok_loop_kit/client.py`)**:
  - Caller-triggered `AbortSignal` cancellations rethrow immediately with zero retries (distinguishing client timeouts from caller aborts), and `sleep()` wakes immediately on abort during backoff.
  - Threaded `perCall` through `finalizeTurn` to post-turn compaction so post-turn `/responses/compact` calls honor `AbortSignal`.
  - Added HTTP-date `Retry-After` parsing alongside numeric seconds in both TypeScript and Python.
  - Protected required `input` and `stream` body fields from being overwritten by `extraBody` / `extra_body`.
- **Transactional turn rollback & accuracy**:
  - Snapshotted transcript messages and loop counters before mutating in `sendMessage`, `sendToolOutputs`, and `streamMessage` (and Python equivalents), restoring pre-turn state on any pre-flight, request, SSE stream error, or post-turn failure.
  - Passed `tools` into `finalizeTurn`'s `estimateInputTokens(this.messages, this.instructions, tools)` in both TypeScript and Python.
  - Allowed `reasoning_effort='none'` for non-`grok-4.7` models while continuing to reject `'none'` on `grok-4.7` and `grok-4.7-*` variants.
- **Spec-compliant SSE streaming**:
  - Added shared `StreamEventAccumulator` (TypeScript + Python) and `iter_sse_events` (Python) with CRLF normalization (safe across split CR/LF chunk boundaries), EOF flush for trailing frames without blank lines, incremental UTF-8 decoding with `errors="replace"`, descriptive errors on `response.failed`, `response.incomplete`, and `error` events instead of fabricating `status: 'completed'`, and preservation of streamed `reasoning` and `function_call` items (including `function_call_arguments.delta`) when `response.completed` is absent.
  - Passed `stream: True` in the payload delivered to custom Python `stream_poster` callbacks.
- **LangChain / LangGraph adapter parity & prefix-hash compaction cache (`src/langgraph.ts`, `python/grok_loop_kit/langchain.py`)**:
  - Made TypeScript `GrokLoopChatModel.bindTools` non-mutating by returning a bound runnable carrying its own `tools` and optional `tool_choice` via `withConfig`, forwarded `tool_choice`, fixed `total_tokens` fallback (`input_tokens + output_tokens`), and removed the spurious non-streaming `handleLLMNewToken` call.
  - Replaced legacy `'fixed'` mode `input.slice(0, -1)` / `input_items[:-1]` with `splitPreFlightCompaction` / `split_preflight_compaction` so `function_call` / `function_call_output` pairs stay intact.
  - Added true token-by-token streaming via `_streamResponseChunks` (TypeScript) and `_stream` / `_astream` (Python).
  - Added bounded SHA-256 canonical prefix-hash compaction caching (`MAX_PREFIX_CACHE_ENTRIES = 8`, stripping pinned ledgers from cache keys) so consecutive turns over budget reuse encrypted compaction items instead of re-compacting the full history from scratch.

## 1.3.2 - 2026-12-26

- **Dependencies:** updated lockfile dev dependencies `@langchain/core` (`1.5.4 -> 1.5.6`), `@langchain/langgraph` (`1.7.8 -> 1.8.1`), and `@langchain/langgraph-sdk` (`1.17.1 -> 1.18.3`) (`#27`).
- **Docs:** upgraded README to the Booyaka Instrument kit with telemetry workflow; synced `.github/readme-spec.json` and release button alt text to `v1.3.2`.
- **Version sync:** bumped version to `1.3.2` across `package.json`, `package-lock.json`, `python/pyproject.toml`, and `python/grok_loop_kit/__init__.py`.

## 1.3.1

Release pipeline migration to npm and PyPI OIDC Trusted Publishing.

- Published both the npm package (with SLSA provenance) and the PyPI package via GitHub Actions OIDC Trusted Publishing (`release.yml`), replacing long-lived registry tokens.

## 1.3.0

200k-cliff-aware dynamic compaction controller, pre-flight oversize guard, and capped plaintext pinned-invariant ledger across Node/TypeScript and Python.

- **Opt-in `costPolicy: 'cliff-aware'` (`cost_policy="cliff-aware"` in Python)**:
  - Keeps default `costPolicy: 'fixed'` behavior 100% backwards-compatible.
  - **Pre-flight oversize guard**: estimates next-request input token size (including pending user messages, tool outputs, `instructions`, and `tools`) before calling `POST /v1/responses`. Forces compaction prior to crossing `cliffTokens - cliffMarginTokens` (default `200000 - 16000 = 184000`), preserving contiguous `function_call` + `function_call_output` + `reasoning` batches when head compaction fits and falling back to full compaction if a single large tool output or post-head transcript still meets or exceeds the threshold.
  - **Premature-compaction skip**: skips schedule/budget compactions below the cliff when projected remaining input savings (`(currentTokens - estimatedRecordTokens) * remainingTurns`) do not exceed compaction cost (`currentTokens + estimatedRecordTokens * compactionOutputCostMultiplier`), tracking `skippedCompactions` and invoking `onCompactionSkip` (`on_compaction_skip`). Always compacts when near the cliff with remaining turns.
- **Capped plaintext pinned-invariant ledger & recall verification**:
  - Added `pinnedInvariants` (`pinned_invariants`) with strict caps (`maxPinnedInvariants` default `16`, `maxPinnedInvariantChars` default `2000`, hard ceiling `16000`) and runtime `setPinnedInvariants` (`set_pinned_invariants`).
  - Re-attaches one canonical `[PINNED INVARIANTS - DO NOT DROP]` system ledger immediately after any verbatim `compaction` item across compaction boundaries without modifying `encrypted_content`.
  - Added post-compaction recall verification (`recallCheckMode`: `'auto' | 'reply' | 'off'`, custom `recallVerifier`, and `onRecallWarning` / `on_recall_warning`).
- **Full Node/TypeScript, Python, and LangChain/LangGraph parity**:
  - Shared policy modules (`src/policy.ts` and `python/grok_loop_kit/policy.py`) wired into `GrokLoopClient`, `AsyncGrokLoopClient`, and both Node and Python `GrokLoopChatModel` adapters.
  - Python `_build_responses_body` and `_post_compact` now pass snapshot copies (`list(input_items)`) so custom in-process posters receive immutable per-turn inputs.

## 1.2.0

Grok 4.7 support, typed reasoning effort, and the Python LangChain/LangGraph adapter.

- **Default model updated to `grok-4.7`**: updated `DEFAULTS.model` in TypeScript (`src/client.ts`, `src/langgraph.ts`) and `DEFAULT_MODEL` in Python (`grok_loop_kit.client`, `grok_loop_kit.langchain`). Still overridable per client via `model`.
- **Typed `reasoning` effort**:
  - TypeScript exports `ReasoningEffort` (`'low' | 'medium' | 'high' | 'xhigh'`) and `ReasoningConfig` (`{ effort?: ReasoningEffort }`), accepting `reasoning` and `reasoningEffort` in `GrokLoopOptions`, `CallOptions`, `GrokLoopChatModelFields`, and `GrokLoopCallOptions`.
  - Python `GrokLoopClient`, `AsyncGrokLoopClient`, and `GrokLoopChatModel` accept `reasoning_effort` (validated against `{"low", "medium", "high", "xhigh"}`) at construction and per call, rejecting invalid values before mutating state.
  - Serializes `reasoning: { effort }` on `/v1/responses` calls without leaking into `/v1/responses/compact`. In TypeScript, `extraBody.reasoning` overrides it only when explicitly set.
- **Python LangChain / LangGraph adapter (`grok_loop_kit.langchain.GrokLoopChatModel`)**:
  - Subclasses `BaseChatModel` with `api_key` env fallback (`XAI_API_KEY` / `GROK_API_KEY`), `model="grok-4.7"`, `compact_every=8`, `compact_at_tokens=8000`, `base_url`, `reasoning_effort`, and injectable `poster` for hermetic tests.
  - `bind_tools` normalizes Pydantic models, LangChain tools, callables, and OpenAI/xAI dicts (preserving `strict`) to xAI's flat `{ type: "function", name, description, parameters }` shape.
  - Converts `SystemMessage`, `HumanMessage`, `AIMessage` (with `tool_calls`), and `ToolMessage` (`function_call_output`), preserves and replays `grok-4.7` `reasoning` items via `AIMessage.additional_kwargs._grokReasoning` in both TypeScript and Python adapters, compacts history on cadence or token budget via `build_compacted_transcript`, implements sync `_generate` and async `_agenerate` (via `AsyncGrokLoopClient`), and attaches `_grokLoopKit` on `AIMessage.response_metadata` alongside `usage_metadata`.
  - Guarded lazy export in `grok_loop_kit.__init__` and `[project.optional-dependencies] langchain = ["langchain-core>=0.3"]` in `pyproject.toml`, keeping the base package dependency-free.
- Fixed TypeScript `GrokLoopChatModel` `turnsSinceCompact` reset and `onCompact` hook invocation on budget-triggered compaction, plus `strict` forwarding in `flattenOpenAiTool`.
- Added `create_response` and `compact_input` on Python `GrokLoopClient` and `AsyncGrokLoopClient`, plus clean HTTP error surfacing on Python `stream_message`.

## 1.1.0

Node engine floor alignment and TypeScript 7 type-resolution fix.

- **Node `>=20` required**: updated `package.json` `engines.node` from `>=18` to `>=20` to match `@langchain/core` (which requires `globalThis.crypto` from Node 19+).
- **TypeScript 7 readiness**: added `"types": ["node"]` to `tsconfig.json` so `@types/node` resolves cleanly under TypeScript 7.

## 1.0.0

First stable release.

- **Native LangChain/LangGraph adapter.** `GrokLoopChatModel` now extends
  `BaseChatModel` (not `ChatOpenAI`) — so it never touches the OpenAI SDK and
  survives `bindTools`/`withConfig`, which on LangChain 1.x clone-and-drop a
  `ChatOpenAI` subclass. Bidirectional message mapping (AIMessage `tool_calls`
  ↔ `function_call` items, ToolMessage ↔ `function_call_output`), tool calls
  parsed onto the returned `AIMessage.tool_calls`, `bindTools` with JSON-schema/
  LangChain tools, and history compaction. Verified end-to-end against a real
  `createReactAgent` tool loop. Works on `@langchain/core` 0.3 and 1.x;
  `@langchain/openai` is no longer required.
- **State persistence**: `getState()` / `loadState()` (Node) and `get_state()` /
  `load_state()` (Python) to snapshot and resume a conversation across processes;
  `reset()` to clear and reuse a client.
- **Per-call controls**: `AbortSignal` (combined with `timeoutMs`) and `extraBody`
  passthrough (temperature, max_output_tokens, …) at construction or per call.
- **Edge cases hardened**: refusal content surfaced as text, reasoning items
  preserved verbatim in the transcript, `incomplete` status passed through.
- Added CI (Node 18/20/22 + Python 3.8/3.11/3.12), 25 Node + 16 Python tests.

## 0.1.0

Initial release.

- `GrokLoopClient` (Node/TS + Python): auto-compaction for xAI Responses API
  agent loops — compacts every `compactEvery` turns or when accumulated tokens
  exceed `compactAtTokens`.
- Verbatim compaction reuse: compaction `output` items are spread back into the
  next request's `input` unmodified, exactly as the xAI docs require. Plain-string
  compaction replies (mocks/gateways) collapse to a single user message.
- Tool-calling loops: assistant output items (incl. `function_call`) are preserved
  verbatim; `getToolCalls()` / `sendToolOutputs()` thread tool results back.
- Resilience: retry with exponential backoff on 429/5xx/network errors (honors
  `Retry-After`), per-request timeout, custom headers.
- Streaming: `streamMessage` (Node) / `stream_message` (Python) parse the SSE
  event stream, deliver text deltas to an `onToken`/`on_token` callback, and
  compact on the same schedule.
- Async Python: `AsyncGrokLoopClient` — non-blocking asyncio facade (send, tool
  outputs, stream, compact), zero extra dependencies.
- `onCompact` hook with drop count, turn, and cumulative savings.
- `_grokLoopKit` bookkeeping on every completion:
  `{ turnsSinceCompact, estimatedTokensSaved, totalCompactions }`.
- `compactAtTokens` compares against the **current rendered context size** (last
  completion's input+output tokens), per xAI's "compact when rendered context is
  above a threshold" guidance — not a cumulative running sum (which fired far too
  eagerly on a 500K-context model). Surfaced by the live hard test.
- `estimatedTokensSaved` computed from the compaction reply's own `usage`
  (pre-compaction `input_tokens` − compacted-record `output_tokens`).
- Live hard test (`scripts/hardtest-live.mjs`): needle-retention through 4 real
  compactions, 22% cumulative-token savings vs a no-compaction control with
  identical recall, live tool round-trip, and live streaming — all verified 7/7.
- LangChain/LangGraph adapter: `GrokLoopChatModel extends ChatOpenAI`.
- Dual CJS + ESM builds with `.d.ts` types; Python package ships `py.typed`.
