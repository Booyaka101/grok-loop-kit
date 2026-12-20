import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  GrokLoopClient,
  PINNED_LEDGER_HEADER,
  estimateInputTokens,
  normalizePinnedInvariants,
  splitPreFlightCompaction,
} from '../dist/index.js';
import { GrokLoopChatModel } from '../dist/langgraph.js';
import { createMockServer } from './mock-server.mjs';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';

async function withMock(mockOpts, fn) {
  const mock = createMockServer(mockOpts);
  const port = await mock.listen();
  const baseUrl = `http://127.0.0.1:${port}/v1`;
  try {
    await fn(baseUrl, mock);
  } finally {
    await mock.close();
  }
}

test('default costPolicy is fixed and preserves backwards-compatible behavior without pre-flight compaction', async () => {
  await withMock({ tokenEstimateUsage: true }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      compactEvery: 8,
      compactAtTokens: 500_000,
    });
    assert.equal(client.costPolicy, 'fixed');
    assert.equal(client.cliffTokens, 200_000);

    // Even a large payload does NOT trigger pre-flight compaction in default 'fixed' mode.
    const bigPayload = 'a'.repeat(12_000);
    await client.sendMessage(bigPayload);
    assert.equal(mock.calls.compact, 0);
    assert.equal(mock.calls.responses, 1);
    assert.equal(client.skippedCompactions, 0);
    assert.equal(client.messages.some((m) => typeof m.content === 'string' && m.content.startsWith(PINNED_LEDGER_HEADER)), false);
  });
});

test('cliff-aware pre-flight guard prevents crossing the 200k input-token pricing cliff', async () => {
  const events = [];
  await withMock({ tokenEstimateUsage: true, compactionArrayOutput: true }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      cliffTokens: 200_000,
      cliffMarginTokens: 16_000,
      compactEvery: 50,
      compactAtTokens: 195_000,
      onCompact: (e) => events.push(e),
    });

    // Each message is ~60k tokens (240k chars). Turn 1: ~60k, Turn 2: ~120k, Turn 3: ~180k,
    // Turn 4 would be ~240k > 184k threshold -> must pre-flight compact BEFORE /responses.
    const chunk = 'w'.repeat(240_000);
    for (let i = 1; i <= 5; i++) {
      await client.sendMessage(`turn-${i}:${chunk}`);
    }

    assert.ok(client.totalCompactions >= 1, 'pre-flight compaction triggered');
    assert.ok(
      events.some((e) => e.reason === 'cliff-preflight' && (e.projectedInputTokens ?? 0) >= 184_000),
      'onCompact reported cliff-preflight with projectedInputTokens',
    );

    const responseReqs = mock.requests.filter((r) => r.path === '/responses');
    assert.equal(responseReqs.length, 5);
    for (const [idx, req] of responseReqs.entries()) {
      const sentTokens = estimateInputTokens(req.input);
      assert.ok(
        sentTokens < 200_000,
        `/responses #${idx + 1} stayed under 200k cliff (got ${sentTokens} tokens)`,
      );
    }
  });
});

test('cliff-aware pre-flight compacts a single huge tool output BEFORE calling /responses', async () => {
  const events = [];
  await withMock({ tokenEstimateUsage: true, emitToolCall: true, compactionArrayOutput: true }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      cliffTokens: 200_000,
      cliffMarginTokens: 16_000,
      compactEvery: 20,
      compactAtTokens: 195_000,
      onCompact: (e) => events.push(e),
    });

    const tools = [{ type: 'function', name: 'read_log', parameters: { type: 'object' } }];
    const r1 = await client.sendMessage('inspect production log', tools);
    const calls = client.getToolCalls(r1);
    assert.equal(calls.length, 1);

    // Single tool output ~210k tokens (840k chars) would blow past the 200k cliff by itself.
    const hugeToolOutput = 'L'.repeat(840_000);
    const r2 = await client.sendToolOutputs(
      [{ call_id: calls[0].call_id, output: hugeToolOutput }],
      tools,
    );

    assert.equal(client.totalCompactions, 1);
    assert.equal(r2._grokLoopKit.turnsSinceCompact, 0);
    assert.equal(events[0].reason, 'cliff-preflight');
    assert.ok(events[0].projectedInputTokens >= 200_000);

    // Order check: /responses/compact happened BEFORE the second /responses call.
    const paths = mock.requests.map((r) => r.path);
    assert.deepEqual(paths, ['/responses', '/responses/compact', '/responses']);

    // The second /responses call must stay well below 200k tokens.
    const secondResponses = mock.requests[2];
    const sentTokens = estimateInputTokens(secondResponses.input, undefined, secondResponses.tools);
    assert.ok(sentTokens < 5_000, `expected compact payload on /responses, got ${sentTokens}`);
    assert.equal(secondResponses.input[0].type, 'compaction');
  });
});

test('cliff-aware head pre-flight compaction keeps function_call and function_call_output paired', async () => {
  await withMock({ tokenEstimateUsage: true, emitToolCall: true, compactionArrayOutput: true }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      cliffTokens: 4_000,
      cliffMarginTokens: 400, // threshold = 3600
      compactEvery: 50,
      compactAtTokens: 50_000,
      minCompactedTokens: 100,
    });

    const tools = [{ type: 'function', name: 'get_weather', parameters: { type: 'object' } }];
    // Build ~2800 tokens of prior history before the tool round-trip.
    const r1 = await client.sendMessage('h1:' + 'x'.repeat(5_600), tools);
    const call1 = client.getToolCalls(r1)[0];
    await client.sendToolOutputs([{ call_id: call1.call_id, output: 'o1:' + 'y'.repeat(5_600) }], tools);

    // Next tool call + moderate 1200-token output pushes total over 3600, while tail fits under 3600.
    const r3 = await client.sendMessage('now check kyoto', tools);
    const call3 = client.getToolCalls(r3)[0];
    await client.sendToolOutputs([{ call_id: call3.call_id, output: 'z'.repeat(4_800) }], tools);

    assert.ok(client.totalCompactions >= 1);
    const lastResponses = mock.requests.filter((r) => r.path === '/responses').at(-1);
    assert.equal(lastResponses.input[0].type, 'compaction');
    assert.ok(
      lastResponses.input.some((i) => i.type === 'function_call' && i.call_id === call3.call_id),
      'matching function_call preserved with its function_call_output',
    );
    assert.ok(
      lastResponses.input.some((i) => i.type === 'function_call_output' && i.call_id === call3.call_id),
      'function_call_output preserved in tail',
    );
    assert.ok(estimateInputTokens(lastResponses.input) < 4_000);
  });
});

test('cliff-aware head pre-flight falls back to full compaction if compacted head + tail still exceeds threshold', async () => {
  await withMock(
    { tokenEstimateUsage: true, compactionArrayOutput: true, compactionOutputTokens: 3_000 },
    async (baseUrl, mock) => {
      const client = new GrokLoopClient('test-key', {
        baseUrl,
        costPolicy: 'cliff-aware',
        cliffTokens: 4_000,
        cliffMarginTokens: 400, // threshold = 3600
        compactEvery: 50,
        compactAtTokens: 50_000,
        minCompactedTokens: 100,
      });

      await client.sendMessage('a'.repeat(10_000)); // ~2500 tok
      // Adding ~1500 tok pushes over 3600; head compaction returns 3000 output_tokens,
      // so 3000 + 1500 = 4500 >= 3600 -> fallback full compaction triggers!
      await client.sendMessage('b'.repeat(6_000));

      assert.equal(mock.calls.compact, 2, 'head compaction followed by full fallback compaction');
      const lastResp = mock.requests.filter((r) => r.path === '/responses').at(-1);
      assert.equal(lastResp.input.length, 1);
      assert.equal(lastResp.input[0].type, 'compaction');
    },
  );
});

test('cliff-aware pre-flight guard also protects streamMessage', async () => {
  await withMock({ tokenEstimateUsage: true, compactionArrayOutput: true }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      cliffTokens: 2_000,
      cliffMarginTokens: 200, // threshold = 1800
      compactEvery: 50,
      compactAtTokens: 50_000,
    });

    const tokens = [];
    await client.streamMessage('s'.repeat(10_000), { onToken: (d) => tokens.push(d) });
    assert.ok(tokens.join('').length > 0);
    assert.equal(mock.calls.compact, 1);
    const paths = mock.requests.map((r) => r.path);
    assert.deepEqual(paths, ['/responses/compact', '/responses']);
    assert.ok(estimateInputTokens(mock.requests[1].input) < 2_000);
  });
});

test('cliff-aware skips premature compaction when projected savings are smaller than compaction cost', async () => {
  const skipped = [];
  await withMock({ inputTokens: 600, outputTokens: 50 }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      compactEvery: 4,
      compactAtTokens: 500,
      expectedRemainingTurns: 4,
      minCompactedTokens: 400,
      onCompactionSkip: (e) => skipped.push(e),
    });

    // At 650 tokens with minCompactedTokens=400, per-turn savings=250, 4*250=1000 <= 650 + 3*400=1850 -> skip!
    for (let i = 1; i <= 4; i++) {
      await client.sendMessage(`short-${i}`);
    }
    assert.equal(mock.calls.compact, 0, 'premature compaction skipped');
    assert.ok(client.skippedCompactions >= 1);
    assert.equal(skipped[0].reason, 'insufficient-savings');
    assert.ok(skipped[0].projectedRemainingSavings <= skipped[0].compactionCost);
  });
});

test('cliff-aware skips compaction when remaining turns are insufficient, but compacts when savings exceed cost or near cliff', async () => {
  const skipped = [];
  await withMock({ inputTokens: 20_000, outputTokens: 500 }, async (baseUrl, mock) => {
    // End of session (expectedTotalTurns=2 -> at turn 2 remainingTurns=0): skip!
    const ending = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      compactEvery: 2,
      compactAtTokens: 100_000,
      expectedTotalTurns: 2,
      onCompactionSkip: (e) => skipped.push(e),
    });
    await ending.sendMessage('t1');
    await ending.sendMessage('t2');
    assert.equal(mock.calls.compact, 0);
    assert.equal(skipped.at(-1).reason, 'no-remaining-turns');

    // Only 1 remaining turn at 20.5k tokens: savings ~16.4k <= cost ~32.8k -> skip!
    const oneLeft = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      compactEvery: 1,
      compactAtTokens: 10_000,
      expectedRemainingTurns: 1,
      onCompactionSkip: (e) => skipped.push(e),
    });
    await oneLeft.sendMessage('t1');
    assert.equal(mock.calls.compact, 0);
    assert.equal(skipped.at(-1).reason, 'insufficient-savings');

    // 4 remaining turns at 20.5k tokens: savings ~65.6k > cost ~32.8k -> COMPACT!
    const worthwhile = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      compactEvery: 1,
      compactAtTokens: 10_000,
      expectedRemainingTurns: 4,
    });
    await worthwhile.sendMessage('t1');
    assert.equal(mock.calls.compact, 1);

    // Near cliff even with only 1 remaining turn -> MUST compact to avoid 2x cliff!
    const nearCliff = new GrokLoopClient('test-key', {
      baseUrl,
      costPolicy: 'cliff-aware',
      cliffTokens: 20_000,
      cliffMarginTokens: 1_000, // threshold = 19k, current = 20.5k >= 19k
      compactEvery: 10,
      compactAtTokens: 50_000,
      expectedRemainingTurns: 1,
    });
    await nearCliff.sendMessage('t1');
    assert.equal(mock.calls.compact, 2);
  });
});

test('pinnedInvariants enforces strict caps and survives multiple compaction boundaries verbatim', async () => {
  // Cap validation tests
  assert.throws(
    () =>
      normalizePinnedInvariants(
        Array.from({ length: 17 }, (_, i) => `inv-${i}`),
        16,
        2000,
      ),
    /exceeds maxPinnedInvariants/,
  );
  assert.throws(
    () => normalizePinnedInvariants(['a'.repeat(120)], 16, 100),
    /exceeds maxPinnedInvariantChars/,
  );
  assert.throws(
    () => new GrokLoopClient('test-key', { maxPinnedInvariantChars: 20_000 }),
    /maxPinnedInvariantChars/,
  );

  // Survival across multiple verbatim array compactions
  const warnings = [];
  await withMock({ compactionArrayOutput: true }, async (baseUrl, mock) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      compactEvery: 3,
      pinnedInvariants: ['CANARY: ORBIT-42', 'Never drop production tables', 'CANARY: ORBIT-42'],
      onRecallWarning: (w) => warnings.push(w),
    });

    assert.deepEqual(client.pinnedInvariants, ['CANARY: ORBIT-42', 'Never drop production tables']);

    for (let i = 1; i <= 7; i++) {
      await client.sendMessage(`turn ${i}`);
    }
    assert.equal(client.totalCompactions, 2);
    // Opaque encrypted_content compaction with intact ledger must not false-warn in 'auto' mode.
    assert.equal(warnings.length, 0);

    // Verbatim compaction item at index 0 untouched, exactly ONE ledger message right after it.
    const lastReq = mock.requests.filter((r) => r.path === '/responses').at(-1);
    assert.equal(lastReq.input[0].type, 'compaction');
    assert.equal(lastReq.input[0].encrypted_content, 'enc(8)');
    const ledgerItems = lastReq.input.filter(
      (m) => m.role === 'system' && typeof m.content === 'string' && m.content.startsWith(PINNED_LEDGER_HEADER),
    );
    assert.equal(ledgerItems.length, 1, 'no duplicate pinned ledgers');
    assert.ok(ledgerItems[0].content.includes('CANARY: ORBIT-42'));
    assert.ok(ledgerItems[0].content.includes('Never drop production tables'));

    // setPinnedInvariants updates ledger in place and enforces cap.
    client.setPinnedInvariants(['CANARY: NOVA-99']);
    assert.throws(() => client.setPinnedInvariants(['z'.repeat(2500)]), /exceeds maxPinnedInvariantChars/);
    const state = JSON.parse(JSON.stringify(client.getState()));
    assert.deepEqual(state.pinnedInvariants, ['CANARY: NOVA-99']);

    const resumed = new GrokLoopClient('test-key', { baseUrl, maxPinnedInvariantChars: 50 });
    assert.throws(
      () => resumed.loadState({ ...state, pinnedInvariants: ['x'.repeat(60)] }),
      /exceeds maxPinnedInvariantChars/,
    );
  });
});

test('post-compaction recall check detects dropped plaintext invariants, missing reply canaries, and custom verifier failures', async () => {
  // 1. Plaintext compactor drops invariants -> warning with remediatedByLedger: true
  const autoWarnings = [];
  await withMock({ compactionArrayOutput: false }, async (baseUrl) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      compactEvery: 2,
      pinnedInvariants: ['CANARY-ALPHA'],
      onRecallWarning: (w) => autoWarnings.push(w),
    });
    await client.sendMessage('m1');
    await client.sendMessage('m2'); // string mock returns "[COMPACTED: ...]" without CANARY-ALPHA
    assert.equal(autoWarnings.length, 1);
    assert.equal(autoWarnings[0].source, 'compaction-output');
    assert.equal(autoWarnings[0].remediatedByLedger, true);
    assert.deepEqual(autoWarnings[0].missingInvariants, ['CANARY-ALPHA']);
  });

  // 2. 'reply' mode checks first assistant reply after compaction
  const replyWarnings = [];
  await withMock(
    {
      compactionArrayOutput: true,
      replyText: (turn) => (turn === 3 ? 'Reply missing the token' : 'All good CANARY-BETA'),
    },
    async (baseUrl) => {
      const client = new GrokLoopClient('test-key', {
        baseUrl,
        compactEvery: 2,
        pinnedInvariants: ['CANARY-BETA'],
        recallCheckMode: 'reply',
        onRecallWarning: (w) => replyWarnings.push(w),
      });
      await client.sendMessage('m1');
      await client.sendMessage('m2'); // compacts
      await client.sendMessage('m3'); // first post-compaction reply misses CANARY-BETA -> warn!
      await client.sendMessage('m4'); // compacts again
      await client.sendMessage('m5'); // reply includes CANARY-BETA -> no warning!

      assert.equal(replyWarnings.length, 1);
      assert.equal(replyWarnings[0].atTurn, 3);
      assert.equal(replyWarnings[0].source, 'post-compaction-reply');
      assert.equal(replyWarnings[0].remediatedByLedger, false);
      assert.deepEqual(replyWarnings[0].missingInvariants, ['CANARY-BETA']);
    },
  );

  // 3. Custom recallVerifier hook
  const customWarnings = [];
  await withMock({ compactionArrayOutput: true }, async (baseUrl) => {
    const client = new GrokLoopClient('test-key', {
      baseUrl,
      compactEvery: 2,
      pinnedInvariants: ['RULE-1'],
      recallVerifier: ({ pinnedInvariants }) => [...pinnedInvariants],
      onRecallWarning: (w) => customWarnings.push(w),
    });
    await client.sendMessage('m1');
    await client.sendMessage('m2');
    await client.sendMessage('m3');
    assert.equal(customWarnings.length, 1);
    assert.equal(customWarnings[0].source, 'custom');
    assert.deepEqual(customWarnings[0].missingInvariants, ['RULE-1']);
  });
});

test('GrokLoopChatModel supports cliff-aware pre-flight guard, premature skip, and pinned invariants', async () => {
  const skipped = [];
  const warnings = [];
  await withMock(
    { tokenEstimateUsage: true, compactionArrayOutput: true, replyText: 'answer without token' },
    async (baseUrl, mock) => {
      const model = new GrokLoopChatModel({
        apiKey: 'test-key',
        grokLoop: {
          baseUrl,
          costPolicy: 'cliff-aware',
          cliffTokens: 4_000,
          cliffMarginTokens: 400, // threshold = 3600
          compactEvery: 2,
          compactAtTokens: 100,
          expectedRemainingTurns: 1,
          pinnedInvariants: ['CANARY-LG'],
          recallCheckMode: 'reply',
          onCompactionSkip: (e) => skipped.push(e),
          onRecallWarning: (w) => warnings.push(w),
        },
      });

      // Tiny history on gen 1 and gen 2: premature compaction skipped!
      await model.invoke([new HumanMessage('hi'), new AIMessage('ok'), new HumanMessage('next')]);
      await model.invoke([new HumanMessage('hi'), new AIMessage('ok'), new HumanMessage('next2')]);
      assert.equal(model.totalCompactions, 0);
      assert.ok(model.skippedCompactions >= 1);
      assert.equal(skipped[0].reason, 'insufficient-savings');

      // Huge single ToolMessage crosses cliffThreshold (3600) -> forced pre-flight compaction!
      await model.invoke([
        new HumanMessage('read big file'),
        new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'read', args: {} }] }),
        new ToolMessage({ content: 'T'.repeat(20_000), tool_call_id: 'c1' }),
      ]);
      assert.equal(model.totalCompactions, 1);
      const lastResp = mock.requests.filter((r) => r.path === '/responses').at(-1);
      assert.ok(estimateInputTokens(lastResp.input) < 4_000);
      assert.equal(lastResp.input[0].type, 'compaction');
      assert.ok(
        lastResp.input.some((m) => m.role === 'system' && m.content?.includes('CANARY-LG')),
        'pinned invariant ledger injected after compaction',
      );
      assert.equal(warnings.length, 1);
      assert.equal(warnings[0].source, 'post-compaction-reply');
    },
  );
});

test('splitPreFlightCompaction keeps parallel function_call and function_call_output batches paired when pendingCount is 1', async () => {
  const transcript = [
    { role: 'user', content: 'u0' },
    { role: 'assistant', content: 'a0' },
    { type: 'reasoning', id: 'rs_1', summary: [] },
    { type: 'function_call', id: 'fc_1', call_id: 'c1', name: 'weather', arguments: '{"city":"Tokyo"}' },
    { type: 'function_call', id: 'fc_2', call_id: 'c2', name: 'weather', arguments: '{"city":"Kyoto"}' },
    { type: 'function_call_output', call_id: 'c1', output: '18C sunny' },
    { type: 'function_call_output', call_id: 'c2', output: '20C clear' },
  ];

  const { head, tail } = splitPreFlightCompaction(transcript, 1);
  assert.equal(head.length, 2);
  assert.deepEqual(
    tail.map((item) => item.call_id ?? item.type),
    ['reasoning', 'c1', 'c2', 'c1', 'c2'],
  );

  // End-to-end GrokLoopChatModel head compaction on parallel ToolMessages keeps all calls/outputs paired.
  await withMock({ tokenEstimateUsage: true, compactionArrayOutput: true }, async (baseUrl, mock) => {
    const model = new GrokLoopChatModel({
      apiKey: 'test-key',
      grokLoop: {
        baseUrl,
        costPolicy: 'cliff-aware',
        cliffTokens: 4_000,
        cliffMarginTokens: 400,
        compactEvery: 50,
        compactAtTokens: 50_000,
        minCompactedTokens: 100,
      },
    });
    await model.invoke([
      new HumanMessage('H'.repeat(14_000)),
      new AIMessage('A'.repeat(2_000)),
      new AIMessage({
        content: '',
        tool_calls: [
          { id: 'c1', name: 'weather', args: { city: 'Tokyo' } },
          { id: 'c2', name: 'weather', args: { city: 'Kyoto' } },
        ],
      }),
      new ToolMessage({ content: '18C sunny', tool_call_id: 'c1' }),
      new ToolMessage({ content: '20C clear', tool_call_id: 'c2' }),
    ]);
    assert.equal(model.totalCompactions, 1);
    const sent = mock.requests.filter((r) => r.path === '/responses').at(-1).input;
    assert.equal(sent[0].type, 'compaction');
    assert.ok(sent.some((i) => i.type === 'function_call' && i.call_id === 'c1'));
    assert.ok(sent.some((i) => i.type === 'function_call' && i.call_id === 'c2'));
    assert.ok(sent.some((i) => i.type === 'function_call_output' && i.call_id === 'c1'));
    assert.ok(sent.some((i) => i.type === 'function_call_output' && i.call_id === 'c2'));
  });
});

test('invalid cliff-aware options throw cleanly without mutating state', () => {
  assert.throws(() => new GrokLoopClient('k', { costPolicy: 'bogus' }), /invalid costPolicy/i);
  assert.throws(() => new GrokLoopClient('k', { cliffTokens: 0 }), /cliffTokens/i);
  assert.throws(
    () => new GrokLoopClient('k', { cliffTokens: 1000, cliffMarginTokens: 1000 }),
    /cliffMarginTokens/i,
  );
  assert.throws(() => new GrokLoopClient('k', { recallCheckMode: 'nope' }), /invalid recallCheckMode/i);
});
