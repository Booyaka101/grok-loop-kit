<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
  <img alt="grok-loop-kit: Automatic Grok 4.7 context compaction for xAI Responses API agent loops across Node, Python, and LangGraph." src=".github/assets/banner-light.svg" width="100%" />
</picture>

<p align="center">
  <a href="#quick-start"><picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" />
    <img alt="Quick Start" src=".github/assets/btn-1-light.svg" height="34" />
  </picture></a>&nbsp;
  <a href="https://www.npmjs.com/package/grok-loop-kit"><picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" />
    <img alt="npm package" src=".github/assets/btn-2-light.svg" height="34" />
  </picture></a>&nbsp;
  <a href="https://github.com/Booyaka101/grok-loop-kit/releases/latest"><picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" />
    <img alt="Release v1.4.0" src=".github/assets/btn-3-light.svg" height="34" />
  </picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/grok-loop-kit/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/grok-loop-kit/ci.yml?branch=main&style=flat-square&label=CI&labelColor=181816&color=1f6f4a" /></a>
  <a href="https://github.com/Booyaka101/grok-loop-kit/actions/workflows/guards.yml"><img alt="Guards" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/grok-loop-kit/guards.yml?branch=main&style=flat-square&label=guards&labelColor=181816&color=5c5a54" /></a>
  <a href="https://www.npmjs.com/package/grok-loop-kit"><img alt="npm" src="https://img.shields.io/npm/v/grok-loop-kit?style=flat-square&label=npm&labelColor=181816&color=c24d2c" /></a>
  <a href="https://pypi.org/project/grok-loop-kit/"><img alt="PyPI" src="https://img.shields.io/pypi/v/grok-loop-kit?style=flat-square&label=pypi&labelColor=181816&color=1f6f4a" /></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-5c5a54?style=flat-square&labelColor=181816" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#usage">Usage</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>
</p>

Long-running agents blow past the context window. xAI ships a [Grok 4.7 context compaction](https://docs.x.ai/developers/advanced-api-usage/context-compaction) endpoint (`POST /v1/responses/compact`) that folds a transcript into a compact record, but you have to call it yourself on the right cadence. `grok-loop-kit` is a drop-in client that does it for you: it compacts **every N turns** or whenever accumulated tokens cross a budget, and hands back the same completion object plus a small bookkeeping field (`_grokLoopKit`) so you can see what it did. Ships for **Node (CJS + ESM + types)** and **Python**, with **LangChain/LangGraph** chat-model adapters for both.

> Requires your own xAI API key (BYOK). Grok 4.7 (`500k` context) is `$2 / $6` per 1M input/output tokens under `200k` prompt tokens (`$4 / $12` at `>= 200k`). This repo develops and tests entirely against a local mock, with **no key or spend needed to build or run the tests.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
  <img alt="Terminal replay of node examples/basic.mjs compacting at turns 8 and 16" src=".github/assets/demo-light.svg" width="100%" />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Quick Start

```bash
npm install grok-loop-kit          # Node (CJS + ESM + types)
pip install grok-loop-kit          # Python (from ./python, zero runtime deps)
```

Optional LangChain / LangGraph peer and extra dependencies:

```bash
# Node: @langchain/core (>=0.3 <2) and optional @langchain/langgraph
npm install @langchain/core @langchain/langgraph

# Python: installs langchain-core>=0.3
pip install "grok-loop-kit[langchain]"
```

```ts
import { GrokLoopClient } from 'grok-loop-kit';

const client = new GrokLoopClient(process.env.XAI_API_KEY!, {
  compactEvery: 8,        // compact on every 8th turn (default)
  compactAtTokens: 8000,  // ...or when the CURRENT rendered context exceeds this (default)
  model: 'grok-4.7',      // default
  reasoning: { effort: 'medium' }, // 'low' | 'medium' | 'high' | 'xhigh'
});

for (const turn of userTurns) {
  const res = await client.sendMessage(turn, tools);
  console.log(res.output);              // raw xAI Responses API output
  console.log(res._grokLoopKit);        // { turnsSinceCompact, estimatedTokensSaved, totalCompactions }
}
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
  <img alt="grok-loop-kit 5-stage compaction pipeline: Append, Pre-flight, Responses API, Compact, Ledger" src=".github/assets/pipeline-light.svg" width="100%" />
</picture>

On each `sendMessage(userContent, tools?)`, `grok-loop-kit` appends the user message to the rolling transcript, calls `POST /v1/responses` with current messages and tools, and when `turnCount % compactEvery === 0` or `accumulatedTokens > compactAtTokens` (the **current rendered context size**, per xAI guidance, not a running sum), calls `POST /v1/responses/compact`, rebuilds the transcript from the compaction result, and resets the counter.

```diff
- turn 8 raw input:  [msg 1, msg 2, ..., msg 16]          # growing linearly toward 200k cliff
+ turn 8 compacted:  [{ type: 'compaction', id, encrypted_content }, system(pinnedInvariants)]
```

### Feature matrix

| Capability | Node | Python |
| --- | :---: | :---: |
| Auto-compaction (turns + token budget) | Yes | Yes |
| Cliff-aware compaction + pre-flight oversize guard | Yes | Yes |
| Capped pinned-invariant ledger + recall warning hook | Yes | Yes |
| Verbatim `encrypted_content` reuse | Yes | Yes |
| Tool-calling loop (`sendToolOutputs`) | Yes | Yes |
| Streaming (SSE) | Yes | Yes |
| Configurable `reasoning` effort (`low`/`medium`/`high`/`xhigh`; `none` on non-`grok-4.7`) | Yes | Yes |
| Retries + timeout + custom headers | Yes | Yes |
| `onCompact` hook | Yes | Yes |
| State persistence (`getState`/`loadState`) | Yes | Yes |
| Per-call abort signal / `extraBody` | Yes | Yes (`extra_body`) |
| asyncio client | No | Yes (`AsyncGrokLoopClient`) |
| LangChain / LangGraph adapter (streaming + prefix cache) | Yes | Yes (`GrokLoopChatModel`) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
  <img alt="grok-loop-kit telemetry: 22% input saved, $2/$6 vs $4/$12 rate tier, 184k/200k cliff guard, 500k context cap" src=".github/assets/metrics-light.svg" width="100%" />
</picture>

Compaction replaces the transcript with one dense `encrypted_content` record. That is a win **once the raw transcript outweighs the record**, meaning long conversations. With very short messages the record can cost more than the messages it replaced, so keep `compactAtTokens` at a realistic size (thousands, not hundreds). Measured on a live 20-turn run with padded context: **22% fewer cumulative input tokens vs a never-compacting control, with identical recall** (see `scripts/hardtest-live.mjs`).

### What `_grokLoopKit` reports

| Field | Meaning |
| --- | --- |
| `turnsSinceCompact` | Turns elapsed since the last compaction (`0` on a turn that just compacted) |
| `estimatedTokensSaved` | Cumulative estimate of context tokens removed, from each compaction reply's `usage` (pre-compaction `input_tokens` minus compacted-record `output_tokens`). An idealized figure; the net on-wire saving also depends on later turns (see the hard-test's measured 22%). |
| `totalCompactions` | Compactions performed over this client's lifetime |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Usage

### Cliff-aware compaction (`costPolicy: 'cliff-aware'`)

Grok 4.7 doubles both input and output token rates at `200k` prompt tokens (`$2/$6` under `200k` vs `$4/$12` at `>= 200k`). The default `costPolicy: 'fixed'` preserves the legacy cadence/budget behavior. Opt into `costPolicy: 'cliff-aware'` to add two cost guards:

1. **Pre-flight oversize guard**: estimates the next request's input size (including pending user messages or huge tool outputs) before calling `POST /v1/responses`. When projected tokens reach `cliffTokens - cliffMarginTokens` (default `200000 - 16000 = 184000`), it compacts prior history first (keeping active `function_call` / `function_call_output` pairs intact), or folds the entire transcript if a single tool output alone would cross the cliff.
2. **Premature-compaction skip**: on schedule/budget boundaries below the cliff, compares projected remaining input savings (`(currentTokens - estimatedRecordTokens) * remainingTurns`) against compaction cost (`currentTokens + estimatedRecordTokens * compactionOutputCostMultiplier`). If compacting costs more than it saves (short transcripts or near end of session), it skips compaction and fires `onCompactionSkip`.

```ts
const client = new GrokLoopClient(process.env.XAI_API_KEY!, {
  costPolicy: 'cliff-aware',
  cliffTokens: 200_000,            // default
  cliffMarginTokens: 16_000,       // default min(16000, floor(cliffTokens * 0.1))
  expectedRemainingTurns: 4,       // default (or set expectedTotalTurns)
  onCompactionSkip: (e) => console.log(`skipped at turn ${e.atTurn}: ${e.reason}`),
});
```

### Pinned-invariant ledger & recall check

Pass `pinnedInvariants` to preserve critical rules or canary markers across compaction boundaries in a dedicated plaintext system message placed right after any verbatim `compaction` item (never modifying `encrypted_content`). Strict caps (`maxPinnedInvariants`, default `16`; `maxPinnedInvariantChars`, default `2000`, hard max `16000`) prevent context bloat.

```ts
const client = new GrokLoopClient(process.env.XAI_API_KEY!, {
  pinnedInvariants: ['CANARY: ORBIT-42', 'Never drop production tables'],
  recallCheckMode: 'auto', // 'auto' | 'reply' | 'off'
  onRecallWarning: (w) => console.warn(w.source, w.missingInvariants, w.remediatedByLedger),
});
```

- `'auto'` (default): checks plaintext compaction outputs for dropped invariants (reporting `remediatedByLedger: true` when the ledger restores them) and runs a custom `recallVerifier` on the first reply after compaction if supplied.
- `'reply'`: additionally verifies that the first assistant reply after compaction contains every pinned invariant.
- `'off'`: disables recall warnings.

Both `costPolicy: 'cliff-aware'` and `pinnedInvariants` work identically in Python (`GrokLoopClient`, `AsyncGrokLoopClient`, and `GrokLoopChatModel`) and the Node `GrokLoopChatModel` adapter.

### Python quick example

```python
from grok_loop_kit import GrokLoopClient

client = GrokLoopClient(
    api_key,
    compact_every=8,
    compact_at_tokens=8000,
    cost_policy="cliff-aware",  # or "fixed" (default)
    cliff_tokens=200_000,
    pinned_invariants=["Never drop production tables"],
    model="grok-4.7",
    reasoning_effort="medium",  # "low" | "medium" | "high" | "xhigh"
)

res = client.send_message("hello", tools=None)
print(res.output)           # raw output
print(res["_grokLoopKit"])  # GrokLoopKitMeta(turnsSinceCompact=..., estimatedTokensSaved=..., totalCompactions=...)

# Override reasoning effort per call
res = client.send_message("verify edge cases", reasoning_effort="xhigh")

# Tool loop
res = client.send_message("weather in Tokyo?", tools=tools)
for call in client.get_tool_calls(res.raw):
    out = run_tool(call["name"], call["arguments"])
    res = client.send_tool_outputs([{"call_id": call["call_id"], "output": out}], tools)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## Reference

<details>
<summary><strong>Node API: overrides, tool loops, streaming, hooks, state, and LangGraph</strong></summary>

Per-call options override the client default:

```ts
await client.sendMessage('deep audit', tools, {
  reasoning: { effort: 'xhigh' }, // or reasoningEffort: 'xhigh'
});
```

#### Correct compaction reuse

The [xAI docs](https://docs.x.ai/developers/advanced-api-usage/context-compaction) require the compaction result to be fed back into the next request's `input` **verbatim**, as a `{ type: 'compaction', id, encrypted_content }` item, never modified. `grok-loop-kit` does exactly that. (A plain-string compaction reply, as some gateways and the bundled mock return, collapses to a single `user` message.) So this works unchanged against the real Grok 4.7 API, not just the mock.

#### Tool-calling loops

Assistant output items (including `function_call`s) are preserved in the transcript verbatim, so tool continuations reference the right `call_id`s:

```ts
let res = await client.sendMessage('weather in Tokyo?', tools);
for (const call of client.getToolCalls(res)) {
  const output = await runTool(call.name, call.arguments);
  res = await client.sendToolOutputs([{ call_id: call.call_id, output }], tools);
}
```

`sendToolOutputs` counts as a turn and compacts on the same schedule. See `examples/tool-loop.mjs`.

#### Streaming

```ts
const res = await client.streamMessage('write a haiku', {
  onToken: (delta) => process.stdout.write(delta),
});
// res is the assembled final completion (+ _grokLoopKit); compaction runs on the
// same schedule as sendMessage. See examples/streaming.mjs.
```

#### Resilience & hooks

```ts
new GrokLoopClient(key, {
  maxRetries: 2,          // retry 429/5xx/network with exponential backoff (honors Retry-After)
  retryBaseMs: 500,
  timeoutMs: 30_000,      // per-request timeout (AbortSignal)
  headers: { 'x-team': 'agents' },
  onCompact: (e) => log(`compacted #${e.totalCompactions} at turn ${e.atTurn}, dropped ${e.droppedMessageCount}`),
});
```

#### Examples & scripts

- `examples/basic.mjs`: 20-turn loop, context flatlining
- `examples/tool-loop.mjs`: tool-calling agent loop
- `examples/streaming.mjs`: streamed tokens with compaction
- `scripts/smoke-live.mjs`: LIVE smoke against real Grok (needs a funded key; spends < $0.01)
- `scripts/hardtest-live.mjs`: LIVE adversarial test: needle-retention through 4 real compactions, cost vs a no-compaction control, live tool round-trip, live streaming

#### State persistence (durable agents)

Snapshot the loop and resume it later in another process, after a restart, per user:

```ts
const state = client.getState();      // JSON-serializable
await kv.set(userId, JSON.stringify(state));
// ...later / elsewhere...
const resumed = new GrokLoopClient(key);
resumed.loadState(JSON.parse(await kv.get(userId)));
await resumed.sendMessage('continue where we left off');
// also: client.reset() to clear state and reuse the client
```

#### LangGraph / LangChain (`grok-loop-kit/langgraph`)

`GrokLoopChatModel` is a first-class `BaseChatModel` you can drop in anywhere a LangChain chat model goes, including LangGraph's `createReactAgent`. Tool calls are parsed onto the returned `AIMessage.tool_calls`, and the incoming history is compacted when it is long or over the token budget.

```ts
import { GrokLoopChatModel } from 'grok-loop-kit/langgraph';
import { createReactAgent } from '@langchain/langgraph/prebuilt';
import { tool } from '@langchain/core/tools';
import { z } from 'zod';

const model = new GrokLoopChatModel({
  apiKey: process.env.XAI_API_KEY,
  model: 'grok-4.7',
  reasoning: { effort: 'medium' },
  grokLoop: { compactEvery: 8, compactAtTokens: 120_000 },
});

const getWeather = tool(async ({ city }) => `18°C, sunny in ${city}`, {
  name: 'get_weather',
  description: 'Get the weather for a city',
  schema: z.object({ city: z.string() }),
});

const agent = createReactAgent({ llm: model, tools: [getWeather] });
const out = await agent.invoke({ messages: [new HumanMessage('weather in Tokyo?')] });
console.log(model.lastMeta); // { turnsSinceCompact, estimatedTokensSaved, totalCompactions }
```

Because LangChain invokes a model with the **full history** each turn, the adapter compacts *that* history (a pure function of the incoming messages) rather than keeping a parallel transcript, so it never double-counts. Verified end-to-end against a real `createReactAgent` tool loop (see `test/langgraph-agent.test.mjs`). Extends `BaseChatModel` (not `ChatOpenAI`), so it never touches the OpenAI SDK and survives `bindTools`/`withConfig`. Works on `@langchain/core` 0.3 and 1.x.

</details>

<details>
<summary><strong>Python API: streaming, asyncio, and LangChain/LangGraph (GrokLoopChatModel)</strong></summary>

```python
# sync streaming
client.stream_message("write a haiku", on_token=lambda d: print(d, end=""))

# asyncio (non-blocking; wraps the sync client in a worker thread, zero deps)
from grok_loop_kit import AsyncGrokLoopClient
aclient = AsyncGrokLoopClient(api_key, reasoning_effort="low")
res = await aclient.send_message("hello")
await aclient.stream_message("stream this", on_token=print)
```

Install the LangChain/LangGraph adapter with `pip install "grok-loop-kit[langchain]"` (requires `langchain-core>=0.3`). `GrokLoopChatModel` subclasses `BaseChatModel`, converts `SystemMessage`, `HumanMessage`, `AIMessage` (including `tool_calls`), and `ToolMessage` items, normalizes Pydantic/LangChain/OpenAI tools to xAI's flat function shape via `bind_tools`, supports both sync `invoke` and async `ainvoke`, and populates `response_metadata["_grokLoopKit"]` and `usage_metadata`.

```python
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import BaseModel, Field
from grok_loop_kit import GrokLoopChatModel

class WeatherInput(BaseModel):
    city: str = Field(description="City name")

model = GrokLoopChatModel(
    model="grok-4.7",
    reasoning_effort="medium",
    compact_every=4,
)
bound = model.bind_tools([WeatherInput])

msgs = [HumanMessage(content="Weather in Tokyo?")]
r1 = bound.invoke(msgs)
msgs.extend([r1, ToolMessage(content="18C sunny", tool_call_id=r1.tool_calls[0]["id"])])
r2 = bound.invoke(msgs)
# ...at turn 4, history compacts via /responses/compact...
print(r4.response_metadata["_grokLoopKit"])
# {'turnsSinceCompact': 0, 'estimatedTokensSaved': 270, 'totalCompactions': 1}
```

Same feature set as the Node client: verbatim compaction reuse, tool round-trips, streaming, retries (`max_retries`, `retry_base_ms`), `timeout`, custom `headers`, and an `on_compact` hook. Zero runtime dependencies on the base package (stdlib `urllib`); pass `poster=` / `stream_poster=` to inject a custom transport (used by the tests). Ships `py.typed`. Live smoke: `python python/smoke_live.py` (needs a funded key).

</details>

<details>
<summary><strong>Limitations</strong></summary>

- Compaction shrinks a conversation that still fits inside Grok 4.7's `500k` context window. It cannot rescue a request that has already exceeded `context_length_exceeded`.
- Compaction `encrypted_content` blobs are opaque and scoped to the xAI team key that created them. Do not modify or reuse them across teams.
- `grok-4.7` accepts `reasoning_effort` values `"low"`, `"medium"`, `"high"` (API default), and `"xhigh"`. Passing `"none"` is rejected on `grok-4.7` (and `grok-4.7-*`), and allowed when targeting other models such as `grok-4.3`.
- `GrokLoopChatModel` caches compacted history prefixes by canonical SHA-256 hash so consecutive turns over budget reuse the encrypted compaction record until the history diverges. Both TypeScript (`_streamResponseChunks`) and Python (`_stream` / `_astream`) stream tokens incrementally from SSE events.

</details>

<details>
<summary><strong>Develop, test, and mock integration</strong></summary>

Building from source requires Node 22 (22.18+), Node 24 (24.11+), or Node 26+ for tsup 9. The published package still supports Node 20+, which CI tests after building with a supported toolchain (Node 20, 22, 24, 26; Python 3.9, 3.11, 3.12, 3.13, 3.14).

```bash
npm install
npm run build       # tsup -> dist/ (CJS + ESM + .d.ts)
npm run typecheck   # tsc --noEmit, strict: true
npm test            # node --test -> 20-turn loop compacts at turns 8 & 16

# Python
cd python && python -m venv .venv && ./.venv/Scripts/python -m pip install -e .
./.venv/Scripts/python test_loop.py
```

Everything runs against `test/mock-server.mjs`, a self-contained mock of xAI's `POST /v1/responses` and `POST /v1/responses/compact`.

#### Using it with the grokscope mock

This package ships its own hermetic mock. If you already run the grokscope mock and want it to answer `/v1/responses/compact` too, add this branch before its `/responses` handler:

```js
if (req.method === 'POST' && req.url?.endsWith('/responses/compact')) {
  let raw = '';
  req.on('data', (c) => (raw += c));
  req.on('end', () => {
    const n = (JSON.parse(raw).input ?? []).length;
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ output: `[COMPACTED: ${n} turns condensed]`, usage: { input_tokens: Math.floor(n / 4) } }));
  });
  return;
}
```

#### Distribution

Published to npm (`grok-loop-kit`) and PyPI (`grok-loop-kit`) via OIDC trusted publishing in `.github/workflows/release.yml`.

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-light.svg" width="100%" />
</picture>

## License

MIT. See [LICENSE](LICENSE).
