import { test } from 'node:test';
import assert from 'node:assert/strict';

import { GrokLoopClient } from '../dist/index.js';
import { createMockServer } from './mock-server.mjs';

/** Spin up the mock, run `fn` with a configured client, always close the server. */
async function withClient(opts, fn) {
  const mock = createMockServer(opts.mock);
  const port = await mock.listen();
  const client = new GrokLoopClient('test-key', {
    baseUrl: `http://127.0.0.1:${port}/v1`,
    ...opts.client,
  });
  try {
    await fn(client, mock);
  } finally {
    await mock.close();
  }
}

test('20-turn loop compacts exactly at turn 8 and turn 16', async () => {
  await withClient({}, async (client, mock) => {
    /** turn number -> compactions performed by the end of that turn */
    const compactionAfterTurn = [];

    for (let turn = 1; turn <= 20; turn++) {
      const before = client.totalCompactions;
      const res = await client.sendMessage(`user message ${turn}`);

      // The completion carries the bookkeeping field.
      assert.ok(res._grokLoopKit, 'completion has _grokLoopKit');
      assert.equal(res._grokLoopKit.totalCompactions, client.totalCompactions);

      if (client.totalCompactions > before) {
        compactionAfterTurn.push(turn);
        // messages.length resets on compaction: a single compacted user message.
        assert.equal(client.messages.length, 1, `messages reset after compaction at turn ${turn}`);
        assert.match(client.messages[0].content, /^\[COMPACTED:/);
        assert.equal(res._grokLoopKit.turnsSinceCompact, 0, 'turnsSinceCompact is 0 on a compaction turn');
      }
    }

    // Compaction happened ONLY at turns 8 and 16.
    assert.deepEqual(compactionAfterTurn, [8, 16]);
    // Exactly two compactions total.
    assert.equal(client.totalCompactions, 2);
    assert.equal(client.totalCompactions, mock.calls.compact);
    // 20 completion calls, 2 compact calls.
    assert.equal(mock.calls.responses, 20);
    assert.equal(mock.calls.compact, 2);
    // Estimated savings accrued.
    assert.ok(client.estimatedTokensSaved > 0, 'estimatedTokensSaved > 0');
  });
});

test('compact request carries the full pre-compaction transcript', async () => {
  await withClient({}, async (client, mock) => {
    for (let i = 1; i <= 8; i++) await client.sendMessage(`m${i}`);
    const compactReq = mock.requests.find((r) => r.path === '/responses/compact');
    assert.ok(compactReq, 'a compaction request was made');
    // 8 user + 8 assistant messages folded in.
    assert.equal(compactReq.input.length, 16);
  });
});

test('token budget triggers compaction when rendered context exceeds the threshold', async () => {
  // Context grows ~60 tokens/message; with a 250-token budget the rendered
  // context crosses the threshold at turn 3 (before the turn-count boundary).
  await withClient({ client: { compactAtTokens: 250 } }, async (client) => {
    await client.sendMessage('t1'); // ctx ~1 msg -> ~90 tok, under 250
    assert.equal(client.totalCompactions, 0);
    await client.sendMessage('t2'); // ctx ~3 msgs -> ~210 tok, under 250
    assert.equal(client.totalCompactions, 0);
    await client.sendMessage('t3'); // ctx ~5 msgs -> ~330 tok, over 250 -> compact
    assert.equal(client.totalCompactions, 1);
    assert.equal(client.messages.length, 1);
    assert.equal(client.accumulatedTokens, 0, 'accumulatedTokens reset after compaction');
  });
});

test('turnsSinceCompact counts up between compactions', async () => {
  await withClient({}, async (client) => {
    const r1 = await client.sendMessage('a');
    assert.equal(r1._grokLoopKit.turnsSinceCompact, 1);
    const r2 = await client.sendMessage('b');
    assert.equal(r2._grokLoopKit.turnsSinceCompact, 2);
  });
});

test('real-API compaction items are spread back into input VERBATIM', async () => {
  await withClient({ mock: { compactionArrayOutput: true } }, async (client, mock) => {
    for (let i = 1; i <= 8; i++) await client.sendMessage(`m${i}`);
    // After compaction the transcript is the verbatim compaction item, untouched.
    assert.equal(client.messages.length, 1);
    assert.deepEqual(client.messages[0], {
      type: 'compaction',
      id: 'cmp_mock_1',
      encrypted_content: 'enc(16)',
    });
    // The 9th turn must send that compaction item back verbatim, then the user msg.
    await client.sendMessage('m9');
    const lastResponses = mock.requests.filter((r) => r.path === '/responses').at(-1);
    assert.equal(lastResponses.input[0].type, 'compaction');
    assert.equal(lastResponses.input[0].encrypted_content, 'enc(16)');
    assert.equal(lastResponses.input.at(-1).role, 'user');
  });
});

test('tool calls: assistant output items preserved and tool outputs threaded', async () => {
  await withClient({ mock: { emitToolCall: true } }, async (client, mock) => {
    const tools = [{ type: 'function', function: { name: 'get_weather' } }];
    const res = await client.sendMessage('weather in Tokyo?', tools);
    const calls = client.getToolCalls(res);
    assert.equal(calls.length, 1, 'a tool call was surfaced');
    assert.equal(calls[0].name, 'get_weather');

    // The function_call item is preserved verbatim in the transcript.
    assert.ok(
      client.messages.some((m) => m.type === 'function_call'),
      'function_call retained in transcript',
    );

    // Submit the result; it is threaded back as function_call_output.
    await client.sendToolOutputs([{ call_id: calls[0].call_id, output: '18C sunny' }], tools);
    const lastReq = mock.requests.filter((r) => r.path === '/responses').at(-1);
    assert.ok(
      lastReq.input.some((i) => i.type === 'function_call_output' && i.output === '18C sunny'),
      'tool output sent back to the API',
    );
    // Two model round-trips => turnCount 2.
    assert.equal(client.turnCount, 2);
  });
});

test('retries transient 429s and still succeeds', async () => {
  await withClient(
    { client: { retryBaseMs: 1 }, mock: { failFirst: 2, failStatus: 429 } },
    async (client, mock) => {
      const res = await client.sendMessage('hi');
      assert.ok(res.output, 'got a completion after retries');
      assert.equal(mock.calls.failed, 2, 'first two attempts failed then recovered');
    },
  );
});

test('gives up after maxRetries and throws', async () => {
  await withClient(
    { client: { retryBaseMs: 1, maxRetries: 1 }, mock: { failFirst: 5, failStatus: 503 } },
    async (client) => {
      await assert.rejects(() => client.sendMessage('hi'), /failed 503/);
    },
  );
});

test('streamMessage delivers tokens and still compacts on schedule', async () => {
  await withClient({}, async (client, mock) => {
    let compactions = 0;
    for (let turn = 1; turn <= 8; turn++) {
      const tokens = [];
      const res = await client.streamMessage(`m${turn}`, { onToken: (d) => tokens.push(d) });
      // Deltas concatenate to the final assistant text.
      const joined = tokens.join('');
      assert.ok(joined.length > 0, `turn ${turn} streamed some tokens`);
      assert.equal(joined, res.output[0].content[0].text, 'deltas match final text');
      compactions = res._grokLoopKit.totalCompactions;
    }
    // Same cadence as sendMessage: compaction at turn 8.
    assert.equal(compactions, 1);
    assert.equal(client.messages.length, 1);
    assert.ok(mock.calls.responses >= 8);
  });
});

test('streaming and non-streaming can be mixed in one loop', async () => {
  await withClient({}, async (client) => {
    await client.sendMessage('plain');
    const r = await client.streamMessage('streamed');
    assert.equal(client.turnCount, 2);
    assert.ok(r.output[0].content[0].text.includes('#2'));
  });
});

test('onCompact hook fires with drop count and turn', async () => {
  const events = [];
  await withClient(
    { client: { onCompact: (e) => events.push(e) } },
    async (client) => {
      for (let i = 1; i <= 16; i++) await client.sendMessage(`m${i}`);
      assert.equal(events.length, 2);
      assert.equal(events[0].totalCompactions, 1);
      assert.equal(events[0].atTurn, 8);
      assert.ok(events[0].droppedMessageCount > 0);
      assert.equal(events[1].atTurn, 16);
    },
  );
});

test('reasoning items are preserved verbatim in the transcript', async () => {
  await withClient({ mock: { emitReasoning: true } }, async (client) => {
    const res = await client.sendMessage('think then answer');
    // Text is still extracted from the message item...
    assert.match(res.output.find((o) => o.type === 'message').content[0].text, /Assistant reply/);
    // ...and the reasoning item is retained in the transcript for the next call.
    assert.ok(client.messages.some((m) => m.type === 'reasoning'), 'reasoning kept in transcript');
  });
});

test('refusal content is surfaced as text', async () => {
  await withClient({ mock: { emitRefusal: true } }, async (client) => {
    const res = await client.sendMessage('do something disallowed');
    const { extractAssistantText } = await import('../dist/index.js');
    assert.equal(extractAssistantText(res), 'I cannot help with that.');
  });
});

test('incomplete status is surfaced, not swallowed', async () => {
  await withClient({ mock: { statusIncomplete: true } }, async (client) => {
    const res = await client.sendMessage('long answer');
    assert.equal(res.status, 'incomplete');
  });
});

test('extraBody is merged into the request body', async () => {
  await withClient(
    { client: { extraBody: { temperature: 0.3 } } },
    async (client, mock) => {
      await client.sendMessage('hi', undefined, { extraBody: { max_output_tokens: 128 } });
      const body = mock.requests.at(-1).body;
      assert.equal(body.temperature, 0.3, 'client-level extraBody applied');
      assert.equal(body.max_output_tokens, 128, 'per-call extraBody applied');
    },
  );
});

test('getState/loadState round-trips a conversation across clients', async () => {
  await withClient({}, async (client, mock) => {
    for (let i = 1; i <= 5; i++) await client.sendMessage(`m${i}`);
    const snapshot = JSON.parse(JSON.stringify(client.getState())); // serializable

    // Resume in a fresh client pointed at the same mock.
    const { GrokLoopClient } = await import('../dist/index.js');
    const resumed = new GrokLoopClient('test-key', {
      baseUrl: client.baseUrl,
    });
    resumed.loadState(snapshot);
    assert.equal(resumed.turnCount, 5);
    assert.equal(resumed.messages.length, client.messages.length);

    // Continuing advances the resumed state correctly.
    await resumed.sendMessage('m6');
    assert.equal(resumed.turnCount, 6);
  });
});

test('reset clears state but keeps configuration', async () => {
  await withClient({}, async (client) => {
    for (let i = 1; i <= 3; i++) await client.sendMessage(`m${i}`);
    client.reset();
    assert.equal(client.turnCount, 0);
    assert.equal(client.messages.length, 0);
    assert.equal(client.totalCompactions, 0);
    // Still usable after reset.
    await client.sendMessage('again');
    assert.equal(client.turnCount, 1);
  });
});

test('per-call AbortSignal cancels the request', async () => {
  await withClient({}, async (client) => {
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(() => client.sendMessage('hi', undefined, { signal: ac.signal }));
  });
});

test('defaults model to grok-4.7 and allows constructor override', async () => {
  await withClient({}, async (client, mock) => {
    assert.equal(client.model, 'grok-4.7');
    await client.sendMessage('hello');
    assert.equal(mock.requests.at(-1).body.model, 'grok-4.7');
  });
  await withClient({ client: { model: 'grok-4.6' } }, async (client, mock) => {
    assert.equal(client.model, 'grok-4.6');
    await client.sendMessage('hello');
    assert.equal(mock.requests.at(-1).body.model, 'grok-4.6');
  });
});

test('reasoning effort serializes on /responses without leaking into /responses/compact', async () => {
  await withClient(
    { client: { compactEvery: 2, reasoning: { effort: 'medium' } } },
    async (client, mock) => {
      await client.sendMessage('turn 1');
      const r1Body = mock.requests.find((r) => r.path === '/responses').body;
      assert.deepEqual(r1Body.reasoning, { effort: 'medium' });

      // Per-call override wins for that turn and does not leak to /responses/compact.
      await client.sendMessage('turn 2', undefined, { reasoning: { effort: 'xhigh' } });
      const respReqs = mock.requests.filter((r) => r.path === '/responses');
      assert.deepEqual(respReqs[1].body.reasoning, { effort: 'xhigh' });

      const compactReq = mock.requests.find((r) => r.path === '/responses/compact');
      assert.ok(compactReq);
      assert.equal('reasoning' in (compactReq.body ?? {}), false);
    },
  );
});

test('extraBody overrides reasoning only when explicitly set and streamMessage honors reasoningEffort', async () => {
  await withClient(
    { client: { reasoningEffort: 'low', extraBody: { temperature: 0.2 } } },
    async (client, mock) => {
      await client.sendMessage('keep client reasoning');
      let body = mock.requests.at(-1).body;
      assert.deepEqual(body.reasoning, { effort: 'low' });
      assert.equal(body.temperature, 0.2);

      await client.sendMessage('undefined extraBody does not clobber', undefined, {
        extraBody: { reasoning: undefined, max_output_tokens: 64 },
      });
      body = mock.requests.at(-1).body;
      assert.deepEqual(body.reasoning, { effort: 'low' });
      assert.equal(body.max_output_tokens, 64);

      await client.sendMessage('explicit extraBody overrides', undefined, {
        extraBody: { reasoning: { effort: 'high' } },
      });
      assert.deepEqual(mock.requests.at(-1).body.reasoning, { effort: 'high' });

      await client.streamMessage('stream override', { reasoningEffort: 'xhigh' });
      assert.deepEqual(mock.requests.at(-1).body.reasoning, { effort: 'xhigh' });
    },
  );
});

test('invalid reasoning effort throws without mutating state', async () => {
  await withClient({}, async (client) => {
    const { GrokLoopClient } = await import('../dist/index.js');
    assert.throws(
      () => new GrokLoopClient('test-key', { reasoning: { effort: 'none' } }),
      /invalid reasoning effort/i,
    );
    assert.throws(
      () => new GrokLoopClient('test-key', { model: 'grok-4.7-2026-01', reasoning: { effort: 'none' } }),
      /invalid reasoning effort/i,
    );
    await assert.rejects(
      () => client.sendMessage('bad', undefined, { reasoningEffort: 'bogus' }),
      /invalid reasoning effort/i,
    );
    assert.equal(client.turnCount, 0);
    assert.equal(client.messages.length, 0);
  });
});

test('reasoning effort none is allowed for non-grok-4.7 models', async () => {
  await withClient(
    { client: { model: 'grok-4.3', reasoning: { effort: 'none' } } },
    async (client, mock) => {
      await client.sendMessage('fast turn');
      assert.deepEqual(mock.requests.at(-1).body.reasoning, { effort: 'none' });
      await client.streamMessage('stream none', { reasoningEffort: 'none' });
      assert.deepEqual(mock.requests.at(-1).body.reasoning, { effort: 'none' });
    },
  );
  await withClient({ client: { model: 'grok-4.6' } }, async (client, mock) => {
    await client.sendMessage('override none', undefined, { reasoningEffort: 'none' });
    assert.deepEqual(mock.requests.at(-1).body.reasoning, { effort: 'none' });
  });
});

test('caller AbortSignal cancels immediately during backoff sleep with zero retries and rolls back state', async () => {
  await withClient(
    {
      client: { maxRetries: 3, retryBaseMs: 60_000 },
      mock: { failFirst: 3, failStatus: 429, failRetryAfter: 60 },
    },
    async (client, mock) => {
      const ac = new AbortController();
      const start = Date.now();
      const timer = setTimeout(() => ac.abort(), 30);
      try {
        await assert.rejects(
          () => client.sendMessage('abort me', undefined, { signal: ac.signal }),
          (err) => err?.name === 'AbortError',
        );
      } finally {
        clearTimeout(timer);
      }
      const elapsed = Date.now() - start;
      assert.ok(elapsed < 2_000, `expected immediate abort during backoff, took ${elapsed}ms`);
      assert.equal(mock.calls.failed, 1, 'no retry after caller abort');
      assert.equal(client.turnCount, 0);
      assert.equal(client.turnsSinceCompact, 0);
      assert.equal(client.messages.length, 0);
    },
  );
});

test('pre-aborted AbortSignal makes zero HTTP calls and leaves transcript clean', async () => {
  await withClient({}, async (client, mock) => {
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(
      () => client.sendMessage('never sent', undefined, { signal: ac.signal }),
      (err) => err?.name === 'AbortError',
    );
    await assert.rejects(
      () => client.streamMessage('never streamed', { signal: ac.signal }),
      (err) => err?.name === 'AbortError',
    );
    assert.equal(mock.calls.responses, 0);
    assert.equal(client.turnCount, 0);
    assert.equal(client.messages.length, 0);
  });
});

test('post-turn compaction receives and honors caller AbortSignal', async () => {
  const http = await import('node:http');
  const ac = new AbortController();
  let compactHits = 0;
  let responseHits = 0;
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => (raw += c));
    req.on('end', () => {
      if (req.url?.endsWith('/responses/compact')) {
        compactHits += 1;
        setTimeout(() => {
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ output: '[COMPACTED: delayed]', usage: { input_tokens: 100, output_tokens: 10 } }));
        }, 500);
        return;
      }
      responseHits += 1;
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({
          id: 'resp_1',
          object: 'response',
          status: 'completed',
          model: 'grok-4.7',
          output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }],
          usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
        }),
      );
      setTimeout(() => ac.abort(), 30);
    });
  });
  const port = await new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
  try {
    const { GrokLoopClient } = await import('../dist/index.js');
    const client = new GrokLoopClient('test-key', {
      baseUrl: `http://127.0.0.1:${port}/v1`,
      compactEvery: 1,
      maxRetries: 2,
      retryBaseMs: 60_000,
    });
    const start = Date.now();
    await assert.rejects(
      () => client.sendMessage('trigger post-turn compact', undefined, { signal: ac.signal }),
      (err) => err?.name === 'AbortError',
    );
    assert.ok(Date.now() - start < 2_000, 'post-turn compaction aborted promptly');
    assert.equal(responseHits, 1);
    assert.equal(compactHits, 1);
    assert.equal(client.turnCount, 0, 'rolled back when post-turn compaction aborted');
    assert.equal(client.totalCompactions, 0);
    assert.equal(client.messages.length, 0);
  } finally {
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
});

test('client timeout still retries while HTTP-date Retry-After is honored', async () => {
  // 1. HTTP-date Retry-After in the past/near-present avoids the 60s retryBaseMs fallback.
  const httpDate = new Date(Date.now() - 5_000).toUTCString();
  await withClient(
    {
      client: { maxRetries: 1, retryBaseMs: 60_000 },
      mock: { failFirst: 1, failStatus: 429, failRetryAfter: httpDate },
    },
    async (client, mock) => {
      const start = Date.now();
      const res = await client.sendMessage('retry-after date');
      assert.ok(res.output);
      assert.equal(mock.calls.failed, 1);
      assert.ok(Date.now() - start < 2_000, 'HTTP-date Retry-After parsed instead of falling back to 60s');
    },
  );

  // 2. Client timeout triggers retry (not misclassified as caller abort).
  const http = await import('node:http');
  let hits = 0;
  const server = http.createServer((req, res) => {
    hits += 1;
    let raw = '';
    req.on('data', (c) => (raw += c));
    req.on('end', () => {
      if (hits === 1) {
        setTimeout(() => {
          if (!res.writableEnded) {
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ id: 'slow', output: [] }));
          }
        }, 300);
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({
          id: 'fast',
          object: 'response',
          status: 'completed',
          output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'recovered' }] }],
          usage: { input_tokens: 5, output_tokens: 5 },
        }),
      );
    });
  });
  const port = await new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
  try {
    const { GrokLoopClient } = await import('../dist/index.js');
    const client = new GrokLoopClient('test-key', {
      baseUrl: `http://127.0.0.1:${port}/v1`,
      timeoutMs: 80,
      maxRetries: 1,
      retryBaseMs: 1,
    });
    const res = await client.sendMessage('timeout then recover');
    assert.equal(res.id, 'fast');
    assert.equal(hits, 2, 'client timeout retried cleanly');
  } finally {
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
});

test('extraBody cannot clobber required input or stream fields', async () => {
  await withClient(
    { client: { extraBody: { input: ['bad'], stream: true } } },
    async (client, mock) => {
      await client.sendMessage('keep input and non-stream', undefined, {
        extraBody: { input: ['worse'], stream: false, max_output_tokens: 32 },
      });
      const body1 = mock.requests.at(-1).body;
      assert.equal(body1.stream, undefined);
      assert.equal(body1.input[0].content, 'keep input and non-stream');
      assert.equal(body1.max_output_tokens, 32);

      await client.streamMessage('keep stream true', {
        extraBody: { input: ['clobber'], stream: false },
      });
      const body2 = mock.requests.at(-1).body;
      assert.equal(body2.stream, true);
      assert.equal(body2.input.at(-1).content, 'keep stream true');
    },
  );
});

test('transactional rollback restores state on failed sendMessage, sendToolOutputs, prepareTurn, and streamMessage', async () => {
  // sendMessage failure (non-retryable 400 on 2nd POST)
  await withClient(
    { client: { maxRetries: 0 }, mock: { failOnPosts: [2], failStatus: 400 } },
    async (client) => {
      await client.sendMessage('turn 1 ok');
      const snapMsgs = structuredClone(client.messages);
      await assert.rejects(() => client.sendMessage('turn 2 fails'), /failed 400/);
      assert.equal(client.turnCount, 1);
      assert.equal(client.turnsSinceCompact, 1);
      assert.deepEqual(client.messages, snapMsgs);
      await client.sendMessage('turn 2 retry ok');
      assert.equal(client.turnCount, 2);
    },
  );

  // sendToolOutputs failure
  await withClient(
    { client: { maxRetries: 0 }, mock: { emitToolCall: true, failOnPosts: [2], failStatus: 500 } },
    async (client) => {
      const r1 = await client.sendMessage('call tool');
      const callId = client.getToolCalls(r1)[0].call_id;
      const snapMsgs = structuredClone(client.messages);
      await assert.rejects(
        () => client.sendToolOutputs([{ call_id: callId, output: 'boom' }]),
        /failed 500/,
      );
      assert.equal(client.turnCount, 1);
      assert.equal(client.turnsSinceCompact, 1);
      assert.deepEqual(client.messages, snapMsgs);
    },
  );

  // prepareTurn pre-flight compaction failure
  await withClient(
    {
      client: {
        costPolicy: 'cliff-aware',
        cliffTokens: 100,
        cliffMarginTokens: 10,
        maxRetries: 0,
      },
      mock: { failCompact: true },
    },
    async (client) => {
      await assert.rejects(() => client.sendMessage('x'.repeat(1_000)), /compact failure|failed 500/);
      assert.equal(client.turnCount, 0);
      assert.equal(client.turnsSinceCompact, 0);
      assert.equal(client.totalCompactions, 0);
      assert.equal(client.messages.length, 0);
    },
  );
});

test('finalizeTurn includes tools in post-compaction token estimation', async () => {
  const http = await import('node:http');
  let compactCalls = 0;
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => (raw += c));
    req.on('end', () => {
      if (req.url?.endsWith('/responses/compact')) {
        compactCalls += 1;
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ output: '[COMPACTED]', usage: { input_tokens: 1000, output_tokens: 50 } }));
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({
          id: 'resp_no_usage',
          object: 'response',
          status: 'completed',
          model: 'grok-4.7',
          output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }],
        }),
      );
    });
  });
  const port = await new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server.address().port)));
  try {
    const { GrokLoopClient } = await import('../dist/index.js');
    const client = new GrokLoopClient('test-key', {
      baseUrl: `http://127.0.0.1:${port}/v1`,
      costPolicy: 'cliff-aware',
      cliffTokens: 50_000,
      compactEvery: 20,
      compactAtTokens: 500,
      expectedRemainingTurns: 10,
      minCompactedTokens: 50,
    });
    const bigTools = [
      {
        type: 'function',
        name: 'huge_tool',
        description: 'd'.repeat(3_000),
        parameters: { type: 'object' },
      },
    ];
    await client.sendMessage('short', bigTools);
    assert.equal(compactCalls, 1, 'tools pushed estimated tokens above compactAtTokens');
  } finally {
    server.closeAllConnections?.();
    await new Promise((resolve) => server.close(resolve));
  }
});

test('SSE handles CRLF, split CR/LF, split multi-byte UTF-8, and trailing frame without blank line', async () => {
  await withClient(
    {
      mock: {
        customSse: (res) => {
          res.writeHead(200, { 'content-type': 'text/event-stream' });
          const part1 = Buffer.from('data: {"type":"response.output_text.delta","delta":"hé', 'utf8');
          const part2 = Buffer.from('llo "}\r', 'utf8');
          const part3 = Buffer.from('\n\r\n', 'utf8');
          // Split a 2-byte UTF-8 character across chunks ("é" = C3 A9).
          const splitText = Buffer.from('data: {"type":"response.output_text.delta","delta":"café"}\r\n\r\n', 'utf8');
          const eIdx = splitText.indexOf(0xc3);
          const trailing = Buffer.from(
            'data: {"type":"response.output_text.delta","delta":"!"}',
            'utf8',
          );
          res.write(part1);
          setTimeout(() => {
            res.write(part2);
            res.write(part3);
            res.write(splitText.subarray(0, eIdx + 1));
            setTimeout(() => {
              res.write(splitText.subarray(eIdx + 1));
              res.write(trailing);
              res.end();
            }, 5);
          }, 5);
        },
      },
    },
    async (client) => {
      const tokens = [];
      const res = await client.streamMessage('utf8 crlf test', { onToken: (d) => tokens.push(d) });
      assert.equal(tokens.join(''), 'héllo café!');
      assert.equal(res.output[0].content[0].text, 'héllo café!');
    },
  );
});

test('SSE response.failed, response.incomplete, and error events throw and roll back state', async () => {
  for (const [label, payload] of [
    ['response.failed', { type: 'response.failed', response: { error: { code: 'server_error', message: 'boom' } } }],
    ['response.incomplete', { type: 'response.incomplete', response: { incomplete_details: { reason: 'max_output_tokens' } } }],
    ['error', { type: 'error', error: { message: 'stream crashed' } }],
  ]) {
    await withClient(
      {
        mock: {
          customSse: (res) => {
            res.writeHead(200, { 'content-type': 'text/event-stream' });
            res.write(`data: {"type":"response.output_text.delta","delta":"partial"}\r\n\r\n`);
            res.write(`data: ${JSON.stringify(payload)}\r\n\r\n`);
            res.end();
          },
        },
      },
      async (client) => {
        await assert.rejects(
          () => client.streamMessage(`trigger ${label}`),
          new RegExp(label.replace('.', '\\.')),
        );
        assert.equal(client.turnCount, 0, `${label} rolled back turnCount`);
        assert.equal(client.turnsSinceCompact, 0, `${label} rolled back turnsSinceCompact`);
        assert.equal(client.messages.length, 0, `${label} rolled back messages`);
      },
    );
  }
});

test('SSE preserves streamed reasoning and function_call items when response.completed is absent', async () => {
  await withClient(
    {
      mock: {
        customSse: (res) => {
          res.writeHead(200, { 'content-type': 'text/event-stream' });
          res.write(`data: ${JSON.stringify({ type: 'response.output_item.done', output_index: 0, item: { type: 'reasoning', id: 'rs_s1', summary: [] } })}\r\n\r\n`);
          res.write(`data: ${JSON.stringify({ type: 'response.output_item.added', output_index: 1, item: { type: 'function_call', id: 'fc_s1', call_id: 'call_s1', name: 'get_weather', arguments: '' } })}\r\n\r\n`);
          res.write(`data: ${JSON.stringify({ type: 'response.function_call_arguments.delta', output_index: 1, delta: '{"city":"Osaka"}' })}\r\n\r\n`);
          res.end();
        },
      },
    },
    async (client) => {
      const res = await client.streamMessage('stream tool');
      assert.ok(res.output.some((i) => i.type === 'reasoning' && i.id === 'rs_s1'));
      const calls = client.getToolCalls(res);
      assert.equal(calls.length, 1);
      assert.equal(calls[0].call_id, 'call_s1');
      assert.equal(calls[0].arguments, '{"city":"Osaka"}');
    },
  );
});
