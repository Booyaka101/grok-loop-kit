"""
Acceptance tests for the Python grok_loop_kit package. Mirrors the TS suite:
a 20-turn loop compacts exactly at turn 8 and turn 16, plus verbatim-compaction,
tool round-trip, retry, and hook coverage.

Uses an injected `poster` that mimics the mock server, so tests are hermetic.
"""

import asyncio
import importlib.util
import os
import sys
import types
from contextlib import contextmanager

from grok_loop_kit import AsyncGrokLoopClient, GrokLoopClient
from grok_loop_kit.client import DEFAULT_MODEL, _RetryableHTTP


def make_stream_poster(input_tokens=120, output_tokens=40):
    """A stream_poster yielding SSE-style event dicts, like the mock's stream mode."""
    state = {"responses": 0}

    def stream_poster(base_url, path, body, api_key, headers=None, timeout=None):
        assert path == "/responses"
        state["responses"] += 1
        turn = state["responses"]
        text = f"streamed reply #{turn}"
        full = {
            "id": f"resp_{turn}", "object": "response", "status": "completed",
            "model": body["model"],
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens},
        }
        for i in range(0, len(text), 6):
            yield {"type": "response.output_text.delta", "delta": text[i:i + 6]}
        yield {"type": "response.completed", "response": full}

    return stream_poster, state


def make_mock_poster(input_tokens=120, output_tokens=40, compaction_array=False,
                     emit_tool_call=False, fail_first=0, scale=False,
                     emit_refusal=False, emit_reasoning=False,
                     token_estimate_usage=False, compaction_output_tokens=None,
                     reply_text=None):
    state = {"responses": 0, "compact": 0, "failed": 0, "to_fail": fail_first, "bodies": [], "paths": []}

    def poster(base_url, path, body, api_key, headers=None, timeout=None):
        import json as _json
        import math as _math
        assert api_key, "api_key forwarded"
        if state["to_fail"] > 0:
            state["to_fail"] -= 1
            state["failed"] += 1
            raise _RetryableHTTP(429, "0", "transient (mock)")

        if path == "/responses/compact":
            n = len(body["input"])
            state["compact"] += 1
            state["paths"].append(path)
            output = (
                [{"type": "compaction", "id": f"cmp_{state['compact']}",
                  "encrypted_content": f"enc({n})"}]
                if compaction_array
                else f"[COMPACTED: {n} turns condensed]"
            )
            compact_in = (
                _math.ceil(len(_json.dumps(body["input"], separators=(",", ":"))) / 4)
                if token_estimate_usage
                else n * 50
            )
            compact_out = (
                compaction_output_tokens
                if compaction_output_tokens is not None
                else (max(200, compact_in // 10) if token_estimate_usage else max(8, n // 2))
            )
            return {
                "id": f"cmp_{state['compact']}",
                "object": "response.compaction",
                "model": body["model"],
                "output": output,
                # Doc semantics: input=pre-compaction tokens, output=compacted record.
                "usage": {"input_tokens": compact_in, "output_tokens": compact_out,
                          "dropped_message_count": n},
            }

        if path == "/responses":
            state["responses"] += 1
            state["paths"].append(path)
            state["bodies"].append(body)
            turn = state["responses"]
            last = body["input"][-1]
            if emit_tool_call and last.get("type") != "function_call_output":
                output = [{"type": "function_call", "id": f"fc_{turn}",
                           "call_id": f"call_{turn}", "name": "get_weather",
                           "arguments": '{"city":"Tokyo"}'}]
            elif emit_refusal:
                output = [{"type": "message", "role": "assistant",
                           "content": [{"type": "refusal", "refusal": "I cannot help with that."}]}]
            else:
                text = (
                    reply_text(turn, body["input"])
                    if callable(reply_text)
                    else (reply_text if reply_text is not None else f"reply #{turn}")
                )
                output = [{"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": text}]}]
            if emit_reasoning:
                output = [{"type": "reasoning", "id": f"rs_{turn}", "summary": []}] + output
            if token_estimate_usage:
                in_tok = _math.ceil(len(_json.dumps(body["input"], separators=(",", ":"))) / 4)
                out_tok = output_tokens
            else:
                in_tok = 60 * len(body["input"]) if scale else input_tokens
                out_tok = 30 if scale else output_tokens
            return {
                "id": f"resp_{turn}", "object": "response", "status": "completed",
                "model": body["model"], "output": output,
                "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                          "total_tokens": in_tok + out_tok},
            }
        raise AssertionError(f"unexpected path {path}")

    return poster, state


def test_20_turn_loop_compacts_at_8_and_16():
    poster, state = make_mock_poster()
    client = GrokLoopClient("test-key", poster=poster)
    compaction_after_turn = []
    for turn in range(1, 21):
        before = client.total_compactions
        res = client.send_message(f"user message {turn}")
        assert res["_grokLoopKit"].totalCompactions == client.total_compactions
        if client.total_compactions > before:
            compaction_after_turn.append(turn)
            assert len(client.messages) == 1
            assert res["_grokLoopKit"].turnsSinceCompact == 0
    assert compaction_after_turn == [8, 16], compaction_after_turn
    assert client.total_compactions == 2
    assert state["compact"] == 2
    assert state["responses"] == 20
    assert client.estimated_tokens_saved > 0
    print("OK: compacted at", compaction_after_turn)


def test_verbatim_compaction_items():
    poster, _ = make_mock_poster(compaction_array=True)
    client = GrokLoopClient("test-key", poster=poster)
    for i in range(1, 9):
        client.send_message(f"m{i}")
    assert client.messages == [
        {"type": "compaction", "id": "cmp_1", "encrypted_content": "enc(16)"}
    ], client.messages
    print("OK: verbatim compaction items")


def test_tool_round_trip():
    poster, _ = make_mock_poster(emit_tool_call=True)
    client = GrokLoopClient("test-key", poster=poster)
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    res = client.send_message("weather?", tools)
    calls = client.get_tool_calls(res.raw)
    assert len(calls) == 1 and calls[0]["name"] == "get_weather"
    assert any(m.get("type") == "function_call" for m in client.messages)
    client.send_tool_outputs([{"call_id": calls[0]["call_id"], "output": "18C sunny"}], tools)
    assert any(
        m.get("type") == "function_call_output" and m.get("output") == "18C sunny"
        for m in client.messages
    )
    assert client.turn_count == 2
    print("OK: tool round-trip")


def test_token_budget_triggers_compaction():
    # Context grows ~60 tokens/message; crosses a 250-token budget at turn 3.
    poster, _ = make_mock_poster(scale=True)
    client = GrokLoopClient("test-key", compact_at_tokens=250, poster=poster)
    client.send_message("t1")  # ~90 tok
    assert client.total_compactions == 0
    client.send_message("t2")  # ~210 tok
    assert client.total_compactions == 0
    client.send_message("t3")  # ~330 tok -> compact
    assert client.total_compactions == 1
    assert len(client.messages) == 1
    assert client.accumulated_tokens == 0
    print("OK: token budget path")


def test_retry_then_success():
    poster, state = make_mock_poster(fail_first=2)
    client = GrokLoopClient("test-key", retry_base_ms=1, poster=poster)
    res = client.send_message("hi")
    assert res.output
    assert state["failed"] == 2
    print("OK: retry then success")


def test_gives_up_after_max_retries():
    poster, _ = make_mock_poster(fail_first=5)
    client = GrokLoopClient("test-key", retry_base_ms=1, max_retries=1, poster=poster)
    try:
        client.send_message("hi")
        raise AssertionError("expected failure")
    except RuntimeError as e:
        assert "failed 429" in str(e)
    print("OK: gives up after max retries")


def test_on_compact_hook():
    events = []
    poster, _ = make_mock_poster()
    client = GrokLoopClient("test-key", on_compact=events.append, poster=poster)
    for i in range(1, 17):
        client.send_message(f"m{i}")
    assert len(events) == 2
    assert events[0].atTurn == 8 and events[1].atTurn == 16
    assert events[0].droppedMessageCount > 0
    print("OK: on_compact hook")


def test_stream_message():
    stream_poster, _ = make_stream_poster()
    client = GrokLoopClient("test-key", stream_poster=stream_poster)
    tokens = []
    res = client.stream_message("hi", on_token=tokens.append)
    joined = "".join(tokens)
    assert joined, "streamed some tokens"
    assert joined == res.output[0]["content"][0]["text"]
    assert client.turn_count == 1
    print("OK: sync stream_message")


def test_stream_compacts_on_schedule():
    stream_poster, _ = make_stream_poster()
    poster, _ = make_mock_poster()  # handles the /responses/compact call at turn 8
    client = GrokLoopClient("test-key", stream_poster=stream_poster, poster=poster)
    for i in range(1, 9):
        client.stream_message(f"m{i}")
    assert client.total_compactions == 1
    assert len(client.messages) == 1
    print("OK: streaming compacts on schedule")


def test_async_client():
    async def run():
        poster, state = make_mock_poster()
        client = AsyncGrokLoopClient("test-key", poster=poster)
        # Sequential turns; verify compaction cadence holds through the async facade.
        for i in range(1, 9):
            await client.send_message(f"m{i}")
        assert client.total_compactions == 1
        assert client.turn_count == 8
        assert len(client.messages) == 1

        # Async streaming.
        sp, _ = make_stream_poster()
        cp, _ = make_mock_poster()  # guard: never fall through to the real API
        sclient = AsyncGrokLoopClient("test-key", stream_poster=sp, poster=cp)
        tokens = []
        res = await sclient.stream_message("hi", on_token=tokens.append)
        assert "".join(tokens) == res.output[0]["content"][0]["text"]
        return True

    assert asyncio.run(run())
    print("OK: async client (send + stream)")


def test_refusal_surfaced():
    from grok_loop_kit import extract_assistant_text
    poster, _ = make_mock_poster(emit_refusal=True)
    client = GrokLoopClient("k", poster=poster)
    res = client.send_message("bad")
    assert extract_assistant_text(res.raw) == "I cannot help with that."
    print("OK: refusal surfaced")


def test_reasoning_preserved():
    poster, _ = make_mock_poster(emit_reasoning=True)
    client = GrokLoopClient("k", poster=poster)
    client.send_message("think")
    assert any(m.get("type") == "reasoning" for m in client.messages)
    print("OK: reasoning preserved")


def test_extra_body_merged():
    poster, state = make_mock_poster()
    client = GrokLoopClient("k", extra_body={"temperature": 0.3}, poster=poster)
    client.send_message("hi")
    assert state["bodies"][-1].get("temperature") == 0.3
    print("OK: extra_body merged")


def test_state_round_trip():
    poster, _ = make_mock_poster()
    client = GrokLoopClient("k", poster=poster)
    for i in range(5):
        client.send_message(f"m{i}")
    import json
    snapshot = json.loads(json.dumps(client.get_state()))

    poster2, _ = make_mock_poster()
    resumed = GrokLoopClient("k", poster=poster2)
    resumed.load_state(snapshot)
    assert resumed.turn_count == 5
    assert len(resumed.messages) == len(client.messages)
    resumed.send_message("m6")
    assert resumed.turn_count == 6
    print("OK: state round-trip")


def test_reset():
    poster, _ = make_mock_poster()
    client = GrokLoopClient("k", poster=poster)
    for i in range(3):
        client.send_message(f"m{i}")
    client.reset()
    assert client.turn_count == 0 and len(client.messages) == 0
    client.send_message("again")
    assert client.turn_count == 1
    print("OK: reset")


def test_default_model_and_reasoning_effort():
    assert DEFAULT_MODEL == "grok-4.7"
    poster, state = make_mock_poster()
    compact_bodies = []

    def tracking_poster(base_url, path, body, api_key, headers=None, timeout=None):
        if path == "/responses/compact":
            compact_bodies.append(body)
        return poster(base_url, path, body, api_key, headers, timeout)

    client = GrokLoopClient(
        "test-key",
        compact_every=2,
        reasoning_effort="medium",
        extra_body={"temperature": 0.2},
        poster=tracking_poster,
    )
    assert client.model == "grok-4.7"
    client.send_message("turn 1")
    assert state["bodies"][0]["model"] == "grok-4.7"
    assert state["bodies"][0]["reasoning"] == {"effort": "medium"}
    assert state["bodies"][0]["temperature"] == 0.2

    # Per-call override, does not leak into /responses/compact.
    client.send_message("turn 2", reasoning_effort="xhigh")
    assert state["bodies"][1]["reasoning"] == {"effort": "xhigh"}
    assert len(compact_bodies) == 1
    assert "reasoning" not in compact_bodies[0]

    # extra_body overrides reasoning only when explicitly set.
    client.send_message("turn 3", extra_body={"reasoning": {"effort": "low"}})
    assert state["bodies"][2]["reasoning"] == {"effort": "low"}

    # Async client supports model override and reasoning_effort.
    async def run_async():
        aposter, astate = make_mock_poster()
        ac = AsyncGrokLoopClient("test-key", model="grok-4.6", reasoning_effort="low", poster=aposter)
        await ac.send_message("a1")
        await ac.send_message("a2", reasoning_effort="high")
        assert astate["bodies"][0]["model"] == "grok-4.6"
        assert astate["bodies"][0]["reasoning"] == {"effort": "low"}
        assert astate["bodies"][1]["reasoning"] == {"effort": "high"}

    asyncio.run(run_async())

    # Invalid effort rejected cleanly without mutating transcript.
    try:
        GrokLoopClient("test-key", reasoning_effort="none")  # type: ignore[arg-type]
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "invalid reasoning_effort" in str(exc)

    before_turns = client.turn_count
    try:
        client.send_message("bad", reasoning_effort="invalid")  # type: ignore[arg-type]
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "invalid reasoning_effort" in str(exc)
    assert client.turn_count == before_turns
    print("OK: default grok-4.7 & reasoning_effort")


@contextmanager
def _with_langchain_stub():
    """Provide a minimal langchain_core stub when langchain-core is not installed."""
    saved = {k: v for k, v in sys.modules.items() if k == "langchain_core" or k.startswith("langchain_core.") or k == "grok_loop_kit.langchain"}
    for key in list(sys.modules):
        if key == "langchain_core" or key.startswith("langchain_core.") or key == "grok_loop_kit.langchain":
            sys.modules.pop(key, None)

    lc = types.ModuleType("langchain_core")
    lm = types.ModuleType("langchain_core.language_models")
    cm = types.ModuleType("langchain_core.language_models.chat_models")
    msgs = types.ModuleType("langchain_core.messages")
    outs = types.ModuleType("langchain_core.outputs")
    utils = types.ModuleType("langchain_core.utils")
    fc = types.ModuleType("langchain_core.utils.function_calling")

    class _BoundRunnable:
        def __init__(self, bound, bound_kwargs):
            self._bound = bound
            self.kwargs = bound_kwargs

        def invoke(self, messages, **kwargs):
            merged = {**self.kwargs, **kwargs}
            return self._bound.invoke(messages, **merged)

        async def ainvoke(self, messages, **kwargs):
            merged = {**self.kwargs, **kwargs}
            return await self._bound.ainvoke(messages, **merged)

        def stream(self, messages, **kwargs):
            merged = {**self.kwargs, **kwargs}
            return self._bound.stream(messages, **merged)

        async def astream(self, messages, **kwargs):
            merged = {**self.kwargs, **kwargs}
            async for chunk in self._bound.astream(messages, **merged):
                yield chunk

    class BaseChatModel:
        def __init__(self, **kwargs):
            for cls in reversed(type(self).__mro__):
                for attr, val in cls.__dict__.items():
                    if not attr.startswith("__") and not callable(val) and not isinstance(val, (property, classmethod, staticmethod)):
                        if not hasattr(self, attr):
                            setattr(self, attr, val)
            for k, v in kwargs.items():
                setattr(self, k, v)
            if hasattr(self, "model_post_init"):
                self.model_post_init(None)

        def bind(self, **kwargs):
            return _BoundRunnable(self, kwargs)

        def invoke(self, messages, **kwargs):
            return self._generate(messages, **kwargs).generations[0].message

        async def ainvoke(self, messages, **kwargs):
            res = await self._agenerate(messages, **kwargs)
            return res.generations[0].message

        def stream(self, messages, **kwargs):
            for chunk in self._stream(messages, **kwargs):
                yield chunk.message

        async def astream(self, messages, **kwargs):
            async for chunk in self._astream(messages, **kwargs):
                yield chunk.message

    class BaseMessage:
        type = "base"

        def __init__(self, content="", **kwargs):
            self.content = content
            for k, v in kwargs.items():
                setattr(self, k, v)

    class SystemMessage(BaseMessage):
        type = "system"

    class HumanMessage(BaseMessage):
        type = "human"

    class AIMessage(BaseMessage):
        type = "ai"

        def __init__(
            self,
            content="",
            tool_calls=None,
            response_metadata=None,
            usage_metadata=None,
            additional_kwargs=None,
            **kwargs,
        ):
            super().__init__(content, **kwargs)
            self.tool_calls = tool_calls or []
            self.response_metadata = response_metadata or {}
            self.usage_metadata = usage_metadata
            self.additional_kwargs = additional_kwargs or {}

    class AIMessageChunk(AIMessage):
        type = "AIMessageChunk"

    class ToolMessage(BaseMessage):
        type = "tool"

        def __init__(self, content="", tool_call_id="", **kwargs):
            super().__init__(content, **kwargs)
            self.tool_call_id = tool_call_id

    class ChatGeneration:
        def __init__(self, message):
            self.message = message

    class ChatGenerationChunk(ChatGeneration):
        pass

    class ChatResult:
        def __init__(self, generations, llm_output=None):
            self.generations = generations
            self.llm_output = llm_output or {}

    def convert_to_openai_tool(tool):
        if isinstance(tool, dict):
            return tool
        if hasattr(tool, "model_json_schema"):
            return {
                "type": "function",
                "function": {
                    "name": getattr(tool, "__name__", "tool"),
                    "description": (getattr(tool, "__doc__", "") or "").strip(),
                    "parameters": tool.model_json_schema(),
                },
            }
        raise ValueError(f"Unsupported stub tool: {tool}")

    cm.BaseChatModel = BaseChatModel
    msgs.BaseMessage = BaseMessage
    msgs.SystemMessage = SystemMessage
    msgs.HumanMessage = HumanMessage
    msgs.AIMessage = AIMessage
    msgs.AIMessageChunk = AIMessageChunk
    msgs.ToolMessage = ToolMessage
    outs.ChatGeneration = ChatGeneration
    outs.ChatGenerationChunk = ChatGenerationChunk
    outs.ChatResult = ChatResult
    fc.convert_to_openai_tool = convert_to_openai_tool

    sys.modules.update(
        {
            "langchain_core": lc,
            "langchain_core.language_models": lm,
            "langchain_core.language_models.chat_models": cm,
            "langchain_core.messages": msgs,
            "langchain_core.outputs": outs,
            "langchain_core.utils": utils,
            "langchain_core.utils.function_calling": fc,
        }
    )
    try:
        yield SystemMessage, HumanMessage, AIMessage, ToolMessage
    finally:
        for key in list(sys.modules):
            if key == "langchain_core" or key.startswith("langchain_core.") or key == "grok_loop_kit.langchain":
                sys.modules.pop(key, None)
        sys.modules.update(saved)


def test_guarded_langchain_import_error():
    saved = {k: v for k, v in sys.modules.items() if k == "langchain_core" or k.startswith("langchain_core.") or k == "grok_loop_kit.langchain"}
    for key in list(sys.modules):
        if key == "langchain_core" or key.startswith("langchain_core.") or key == "grok_loop_kit.langchain":
            sys.modules.pop(key, None)
    sys.modules["langchain_core"] = None  # force ImportError even if installed
    try:
        import grok_loop_kit
        try:
            getattr(grok_loop_kit, "GrokLoopChatModel")
            raise AssertionError("expected ImportError")
        except ImportError as exc:
            assert "pip install grok-loop-kit[langchain]" in str(exc)
    finally:
        sys.modules.pop("langchain_core", None)
        sys.modules.pop("grok_loop_kit.langchain", None)
        sys.modules.update(saved)
    print("OK: guarded GrokLoopChatModel import error")


def test_langchain_chat_model_loop():
    with _with_langchain_stub() as (SystemMessage, HumanMessage, AIMessage, ToolMessage):
        import grok_loop_kit
        GrokLoopChatModel = grok_loop_kit.GrokLoopChatModel

        poster, state = make_mock_poster(compaction_array=True, emit_tool_call=True)
        compact_bodies = []

        def tracking_poster(base_url, path, body, api_key, headers=None, timeout=None):
            if path == "/responses/compact":
                compact_bodies.append(body)
            return poster(base_url, path, body, api_key, headers, timeout)

        # Env key fallback check
        prev_xai = os.environ.get("XAI_API_KEY")
        os.environ["XAI_API_KEY"] = "env-xai-key"
        try:
            model = GrokLoopChatModel(
                model="grok-4.7",
                reasoning_effort="medium",
                compact_every=4,
                poster=tracking_poster,
            )
            assert model.engine.api_key == "env-xai-key"
        finally:
            if prev_xai is None:
                os.environ.pop("XAI_API_KEY", None)
            else:
                os.environ["XAI_API_KEY"] = prev_xai

        class PydanticToolLike:
            """Fake weather schema."""
            @staticmethod
            def model_json_schema():
                return {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}

        bound = model.bind_tools([
            PydanticToolLike,
            {"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object"}}},
        ])
        assert all(t["type"] == "function" and "function" not in t for t in bound.kwargs["tools"])
        assert bound.kwargs["tools"][0]["name"] == "PydanticToolLike"
        assert bound.kwargs["tools"][1]["name"] == "ping"

        # Multi-turn tool loop across 4 turns -> compacts at turn 4
        msgs = [SystemMessage("Be concise."), HumanMessage("Weather in Tokyo?")]
        r1 = bound.invoke(msgs)
        assert isinstance(r1, AIMessage) and len(r1.tool_calls) == 1
        assert state["bodies"][0]["model"] == "grok-4.7"
        assert state["bodies"][0]["reasoning"] == {"effort": "medium"}
        msgs.extend([r1, ToolMessage("18C sunny", tool_call_id=r1.tool_calls[0]["id"])])

        r2 = bound.invoke(msgs)
        assert any(i.get("type") == "function_call_output" and i.get("output") == "18C sunny" for i in state["bodies"][1]["input"])
        msgs.extend([r2, HumanMessage("Now Kyoto?")])

        r3 = bound.invoke(msgs)
        msgs.extend([r3, ToolMessage("20C clear", tool_call_id=r3.tool_calls[0]["id"])])

        r4 = bound.invoke(msgs)
        assert len(compact_bodies) == 1
        assert "reasoning" not in compact_bodies[0]
        assert state["bodies"][3]["input"][0]["type"] == "compaction"
        assert r4.response_metadata["_grokLoopKit"] == {
            "turnsSinceCompact": 0,
            "estimatedTokensSaved": model.estimated_tokens_saved,
            "totalCompactions": 1,
        }
        assert r4.usage_metadata["input_tokens"] > 0

        # Async path (_agenerate via AsyncGrokLoopClient)
        async def run_async():
            ar = await bound.ainvoke([HumanMessage("async check")], reasoning_effort="xhigh")
            assert state["bodies"][-1]["reasoning"] == {"effort": "xhigh"}
            assert ar.response_metadata["_grokLoopKit"]["totalCompactions"] == 1

        asyncio.run(run_async())

        # Over-budget compaction trigger on GrokLoopChatModel
        budget_model = GrokLoopChatModel(compact_at_tokens=50, compact_every=8, poster=tracking_poster)
        budget_res = budget_model.invoke([
            HumanMessage("This is a long enough message to trigger the token budget compaction."),
            AIMessage("And a long assistant reply that pushes estimated tokens well past fifty."),
            HumanMessage("Newest turn following compacted head."),
        ])
        assert budget_model.total_compactions == 1
        assert budget_res.response_metadata["_grokLoopKit"]["turnsSinceCompact"] == 0

        # Invalid per-call reasoning_effort rejects before compacting or mutating state.
        compact_before = len(compact_bodies)
        resp_before = state["responses"]
        try:
            budget_model.invoke(
                [HumanMessage("a"), AIMessage("b"), HumanMessage("c")],
                reasoning_effort="none",
            )
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "invalid reasoning_effort" in str(exc)
        assert len(compact_bodies) == compact_before
        assert state["responses"] == resp_before

        # Reasoning items are preserved on additional_kwargs and replayed verbatim.
        r_poster, r_state = make_mock_poster(emit_reasoning=True)
        r_model = GrokLoopChatModel(poster=r_poster)
        first = r_model.invoke([HumanMessage("think")])
        stored = first.additional_kwargs.get("_grokReasoning")
        assert isinstance(stored, list) and stored[0]["type"] == "reasoning"
        r_model.invoke([HumanMessage("think"), first, HumanMessage("follow up")])
        assert any(
            item.get("type") == "reasoning" and item.get("id") == stored[0]["id"]
            for item in r_state["bodies"][-1]["input"]
        )
    print("OK: GrokLoopChatModel multi-turn tool loop + async + compaction")


def test_real_langchain_core_if_installed():
    if importlib.util.find_spec("langchain_core") is None:
        print("SKIP: langchain-core not installed")
        return

    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from pydantic import BaseModel, Field
    from grok_loop_kit import GrokLoopChatModel

    class GetWeather(BaseModel):
        city: str = Field(description="City name")

    poster, state = make_mock_poster(compaction_array=True, emit_tool_call=True, emit_reasoning=True)
    compact_bodies = []

    def tracking_poster(base_url, path, body, api_key, headers=None, timeout=None):
        if path == "/responses/compact":
            compact_bodies.append(body)
        return poster(base_url, path, body, api_key, headers, timeout)

    model = GrokLoopChatModel(
        api_key="test-key",
        model="grok-4.7",
        reasoning_effort="medium",
        compact_every=4,
        poster=tracking_poster,
    )
    bound = model.bind_tools([GetWeather])
    msgs = [SystemMessage(content="Be concise."), HumanMessage(content="Weather in Tokyo?")]
    r1 = bound.invoke(msgs)
    assert r1.additional_kwargs["_grokReasoning"][0]["type"] == "reasoning"
    msgs.extend([r1, ToolMessage(content="18C sunny", tool_call_id=r1.tool_calls[0]["id"])])
    r2 = bound.invoke(msgs)
    assert any(item.get("type") == "reasoning" for item in state["bodies"][1]["input"])
    msgs.extend([r2, HumanMessage(content="Kyoto?")])
    r3 = bound.invoke(msgs)
    msgs.extend([r3, ToolMessage(content="20C clear", tool_call_id=r3.tool_calls[0]["id"])])
    r4 = bound.invoke(msgs)
    assert len(compact_bodies) == 1
    assert r4.response_metadata["_grokLoopKit"]["totalCompactions"] == 1
    ar = asyncio.run(bound.ainvoke([HumanMessage(content="async")], reasoning_effort="xhigh"))
    assert len(ar.tool_calls) == 1 and ar.tool_calls[0]["name"] == "get_weather"
    assert state["bodies"][-1]["reasoning"] == {"effort": "xhigh"}
    print("OK: real langchain-core GrokLoopChatModel integration")


def test_stream_http_error_raises_runtime_error():
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(429)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"rate limited"}')

        def log_message(self, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = GrokLoopClient("test-key", base_url=f"http://127.0.0.1:{port}/v1")
        try:
            client.stream_message("hi")
            raise AssertionError("expected RuntimeError")
        except RuntimeError as exc:
            assert "failed 429" in str(exc)
    finally:
        server.shutdown()
        server.server_close()
    print("OK: stream HTTP error surfaced cleanly")


def test_cliff_aware_prevents_200k_crossing():
    from grok_loop_kit import estimate_input_tokens
    events = []
    poster, state = make_mock_poster(token_estimate_usage=True, compaction_array=True)
    client = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=200_000,
        cliff_margin_tokens=16_000,
        compact_every=50,
        compact_at_tokens=195_000,
        on_compact=events.append,
        poster=poster,
    )
    chunk = "w" * 240_000  # ~60k tokens
    for i in range(1, 6):
        client.send_message(f"turn-{i}:{chunk}")

    assert client.total_compactions >= 1
    assert any(
        e.reason == "cliff-preflight" and (e.projectedInputTokens or 0) >= 184_000
        for e in events
    )
    assert len(state["bodies"]) == 5
    for idx, body in enumerate(state["bodies"], 1):
        sent = estimate_input_tokens(body["input"])
        assert sent < 200_000, f"/responses #{idx} crossed 200k cliff: {sent}"
    print("OK: cliff-aware prevents 200k crossing")


def test_cliff_aware_huge_single_tool_output_and_head_pairing():
    from grok_loop_kit import estimate_input_tokens

    # 1. Huge single tool output forces full pre-flight compaction BEFORE /responses
    events = []
    poster, state = make_mock_poster(
        token_estimate_usage=True, emit_tool_call=True, compaction_array=True
    )
    client = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=200_000,
        cliff_margin_tokens=16_000,
        compact_every=20,
        compact_at_tokens=195_000,
        on_compact=events.append,
        poster=poster,
    )
    tools = [{"type": "function", "name": "read_log", "parameters": {"type": "object"}}]
    r1 = client.send_message("inspect log", tools)
    call_id = client.get_tool_calls(r1.raw)[0]["call_id"]
    r2 = client.send_tool_outputs([{"call_id": call_id, "output": "L" * 840_000}], tools)

    assert client.total_compactions == 1
    assert r2["_grokLoopKit"].turnsSinceCompact == 0
    assert events[0].reason == "cliff-preflight"
    assert state["paths"] == ["/responses", "/responses/compact", "/responses"]
    assert estimate_input_tokens(state["bodies"][1]["input"], tools=tools) < 5_000
    assert state["bodies"][1]["input"][0]["type"] == "compaction"

    # 2. Head pre-flight compaction preserves function_call + function_call_output pairing
    p2, s2 = make_mock_poster(
        token_estimate_usage=True, emit_tool_call=True, compaction_array=True
    )
    c2 = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=4_000,
        cliff_margin_tokens=400,
        compact_every=50,
        compact_at_tokens=50_000,
        min_compacted_tokens=100,
        poster=p2,
    )
    first = c2.send_message("h1:" + "x" * 5_600, tools)
    c2.send_tool_outputs(
        [{"call_id": c2.get_tool_calls(first.raw)[0]["call_id"], "output": "y" * 5_600}], tools
    )
    third = c2.send_message("now check kyoto", tools)
    cid3 = c2.get_tool_calls(third.raw)[0]["call_id"]
    c2.send_tool_outputs([{"call_id": cid3, "output": "z" * 4_800}], tools)

    last_input = s2["bodies"][-1]["input"]
    assert last_input[0]["type"] == "compaction"
    assert any(i.get("type") == "function_call" and i.get("call_id") == cid3 for i in last_input)
    assert any(
        i.get("type") == "function_call_output" and i.get("call_id") == cid3 for i in last_input
    )
    assert estimate_input_tokens(last_input) < 4_000

    # 3. Head compaction falls back to full compaction if compacted head + tail still >= threshold
    p3, s3 = make_mock_poster(
        token_estimate_usage=True, compaction_array=True, compaction_output_tokens=3_000
    )
    c3 = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=4_000,
        cliff_margin_tokens=400,
        compact_every=50,
        compact_at_tokens=50_000,
        min_compacted_tokens=100,
        poster=p3,
    )
    c3.send_message("a" * 10_000)
    c3.send_message("b" * 6_000)
    assert s3["compact"] == 2
    assert len(s3["bodies"][-1]["input"]) == 1
    assert s3["bodies"][-1]["input"][0]["type"] == "compaction"

    # 4. Pre-flight guard protects stream_message as well
    sp, _ = make_stream_poster()
    cp, cs = make_mock_poster(token_estimate_usage=True, compaction_array=True)
    sc = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=2_000,
        cliff_margin_tokens=200,
        compact_every=50,
        compact_at_tokens=50_000,
        stream_poster=sp,
        poster=cp,
    )
    sc.stream_message("s" * 10_000)
    assert cs["compact"] == 1
    print("OK: cliff-aware tool output, head pairing, fallback, and stream pre-flight")


def test_cliff_aware_premature_skip_and_worthwhile_compaction():
    skipped = []
    poster, state = make_mock_poster(input_tokens=600, output_tokens=50)
    small = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        compact_every=4,
        compact_at_tokens=500,
        expected_remaining_turns=4,
        min_compacted_tokens=400,
        on_compaction_skip=skipped.append,
        poster=poster,
    )
    for i in range(4):
        small.send_message(f"short-{i}")
    assert state["compact"] == 0
    assert small.skipped_compactions >= 1
    assert skipped[0].reason == "insufficient-savings"
    assert skipped[0].projectedRemainingSavings <= skipped[0].compactionCost

    # End-of-session (expected_total_turns reached) skips compaction
    p2, s2 = make_mock_poster(input_tokens=20_000, output_tokens=500)
    sk2 = []
    ending = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        compact_every=2,
        compact_at_tokens=100_000,
        expected_total_turns=2,
        on_compaction_skip=sk2.append,
        poster=p2,
    )
    ending.send_message("t1")
    ending.send_message("t2")
    assert s2["compact"] == 0
    assert sk2[-1].reason == "no-remaining-turns"

    # 1 remaining turn at 20.5k skips; 4 remaining turns compacts; near-cliff compacts even with 1 turn
    one_left = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        compact_every=1,
        compact_at_tokens=10_000,
        expected_remaining_turns=1,
        poster=p2,
    )
    one_left.send_message("t1")
    assert s2["compact"] == 0

    worthwhile = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        compact_every=1,
        compact_at_tokens=10_000,
        expected_remaining_turns=4,
        poster=p2,
    )
    worthwhile.send_message("t1")
    assert s2["compact"] == 1

    near_cliff = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=20_000,
        cliff_margin_tokens=1_000,
        compact_every=10,
        compact_at_tokens=50_000,
        expected_remaining_turns=1,
        poster=p2,
    )
    near_cliff.send_message("t1")
    assert s2["compact"] == 2
    print("OK: cliff-aware premature compaction skip and break-even")


def test_pinned_invariants_caps_survival_and_recall_warnings():
    import json as _json
    from grok_loop_kit import PINNED_LEDGER_HEADER, normalize_pinned_invariants

    # Strict cap validation
    try:
        normalize_pinned_invariants([f"inv-{i}" for i in range(17)], max_items=16, max_chars=2000)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "exceeds max_pinned_invariants" in str(exc)

    try:
        normalize_pinned_invariants(["a" * 120], max_items=16, max_chars=100)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "exceeds max_pinned_invariant_chars" in str(exc)

    # Survival across multiple verbatim array compactions without false warnings
    warnings = []
    poster, state = make_mock_poster(compaction_array=True)
    client = GrokLoopClient(
        "test-key",
        compact_every=3,
        pinned_invariants=["CANARY: ORBIT-42", "Never drop production tables", "CANARY: ORBIT-42"],
        on_recall_warning=warnings.append,
        poster=poster,
    )
    assert client.pinned_invariants == ["CANARY: ORBIT-42", "Never drop production tables"]
    for i in range(1, 8):
        client.send_message(f"turn {i}")
    assert client.total_compactions == 2
    assert warnings == []

    last_input = state["bodies"][-1]["input"]
    assert last_input[0]["type"] == "compaction"
    ledgers = [
        m for m in last_input
        if m.get("role") == "system" and isinstance(m.get("content"), str)
        and m["content"].startswith(PINNED_LEDGER_HEADER)
    ]
    assert len(ledgers) == 1
    assert "CANARY: ORBIT-42" in ledgers[0]["content"]
    assert "Never drop production tables" in ledgers[0]["content"]

    # State round-trip + cap enforcement on load_state
    client.set_pinned_invariants(["CANARY: NOVA-99"])
    snap = _json.loads(_json.dumps(client.get_state()))
    assert snap["pinned_invariants"] == ["CANARY: NOVA-99"]
    resumed = GrokLoopClient("test-key", max_pinned_invariant_chars=50, poster=poster)
    try:
        resumed.load_state({**snap, "pinned_invariants": ["x" * 60]})
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "exceeds max_pinned_invariant_chars" in str(exc)

    # Plaintext compactor dropping invariants -> warning with remediatedByLedger=True
    auto_warnings = []
    p_plain, _ = make_mock_poster(compaction_array=False)
    c_plain = GrokLoopClient(
        "test-key",
        compact_every=2,
        pinned_invariants=["CANARY-ALPHA"],
        on_recall_warning=auto_warnings.append,
        poster=p_plain,
    )
    c_plain.send_message("m1")
    c_plain.send_message("m2")
    assert len(auto_warnings) == 1
    assert auto_warnings[0].source == "compaction-output"
    assert auto_warnings[0].remediatedByLedger is True
    assert auto_warnings[0].missingInvariants == ["CANARY-ALPHA"]

    # 'reply' mode checks first assistant reply after compaction
    reply_warnings = []
    p_reply, _ = make_mock_poster(
        compaction_array=True,
        reply_text=lambda turn, _inp: "missing token" if turn == 3 else "kept CANARY-BETA",
    )
    c_reply = GrokLoopClient(
        "test-key",
        compact_every=2,
        pinned_invariants=["CANARY-BETA"],
        recall_check_mode="reply",
        on_recall_warning=reply_warnings.append,
        poster=p_reply,
    )
    for i in range(1, 6):
        c_reply.send_message(f"m{i}")
    assert len(reply_warnings) == 1
    assert reply_warnings[0].atTurn == 3
    assert reply_warnings[0].source == "post-compaction-reply"
    assert reply_warnings[0].remediatedByLedger is False

    # Custom recall_verifier hook
    custom_warnings = []
    c_custom = GrokLoopClient(
        "test-key",
        compact_every=2,
        pinned_invariants=["RULE-1"],
        recall_verifier=lambda ctx: list(ctx.pinnedInvariants),
        on_recall_warning=custom_warnings.append,
        poster=poster,
    )
    c_custom.send_message("m1")
    c_custom.send_message("m2")
    c_custom.send_message("m3")
    assert len(custom_warnings) == 1
    assert custom_warnings[0].source == "custom"
    print("OK: pinned invariants caps, survival, and recall warnings")


def test_async_and_langchain_cliff_aware_parity():
    from grok_loop_kit import estimate_input_tokens

    # AsyncGrokLoopClient exposes cliff-aware properties and runs pre-flight guard
    async def run_async_client():
        poster, state = make_mock_poster(token_estimate_usage=True, compaction_array=True)
        ac = AsyncGrokLoopClient(
            "test-key",
            cost_policy="cliff-aware",
            cliff_tokens=4_000,
            cliff_margin_tokens=400,
            pinned_invariants=["CANARY-ASYNC"],
            poster=poster,
        )
        assert ac.cost_policy == "cliff-aware"
        assert ac.pinned_invariants == ["CANARY-ASYNC"]
        await ac.send_message("A" * 20_000)
        assert ac.total_compactions == 1
        assert estimate_input_tokens(state["bodies"][0]["input"]) < 4_000

    asyncio.run(run_async_client())

    # GrokLoopChatModel sync + async cliff-aware + premature skip + pinned invariants
    with _with_langchain_stub() as (_SystemMessage, HumanMessage, AIMessage, ToolMessage):
        import grok_loop_kit
        GrokLoopChatModel = grok_loop_kit.GrokLoopChatModel

        skipped = []
        warnings = []
        poster, state = make_mock_poster(
            token_estimate_usage=True, compaction_array=True, reply_text="reply without token"
        )
        model = GrokLoopChatModel(
            cost_policy="cliff-aware",
            cliff_tokens=4_000,
            cliff_margin_tokens=400,
            compact_every=2,
            compact_at_tokens=100,
            expected_remaining_turns=1,
            pinned_invariants=["CANARY-LC"],
            recall_check_mode="reply",
            on_compaction_skip=skipped.append,
            on_recall_warning=warnings.append,
            poster=poster,
        )
        model.invoke([HumanMessage("hi"), AIMessage("ok"), HumanMessage("next")])
        model.invoke([HumanMessage("hi"), AIMessage("ok"), HumanMessage("next2")])
        assert model.total_compactions == 0
        assert model.skipped_compactions >= 1
        assert skipped[0].reason == "insufficient-savings"

        model.invoke([
            HumanMessage("read file"),
            AIMessage("", tool_calls=[{"id": "c1", "name": "read", "args": {}}]),
            ToolMessage("T" * 20_000, tool_call_id="c1"),
        ])
        assert model.total_compactions == 1
        last_input = state["bodies"][-1]["input"]
        assert estimate_input_tokens(last_input) < 4_000
        assert last_input[0]["type"] == "compaction"
        assert any(m.get("role") == "system" and "CANARY-LC" in (m.get("content") or "") for m in last_input)
        assert len(warnings) == 1
        assert warnings[0].source == "post-compaction-reply"

        # Async _agenerate pre-flight cliff guard
        async def run_async_lc():
            await model.ainvoke([
                HumanMessage("read another file"),
                AIMessage("", tool_calls=[{"id": "c2", "name": "read", "args": {}}]),
                ToolMessage("U" * 20_000, tool_call_id="c2"),
            ])
            assert model.total_compactions == 2
            assert estimate_input_tokens(state["bodies"][-1]["input"]) < 4_000

        asyncio.run(run_async_lc())
    print("OK: async and GrokLoopChatModel cliff-aware parity")


def test_split_preflight_parallel_tool_calls_with_pending_count_1():
    from grok_loop_kit import split_preflight_compaction

    transcript = [
        {"role": "user", "content": "u0"},
        {"role": "assistant", "content": "a0"},
        {"type": "reasoning", "id": "rs_1", "summary": []},
        {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "weather", "arguments": '{"city":"Tokyo"}'},
        {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "weather", "arguments": '{"city":"Kyoto"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "18C sunny"},
        {"type": "function_call_output", "call_id": "c2", "output": "20C clear"},
    ]
    head, tail = split_preflight_compaction(transcript, pending_count=1)
    assert len(head) == 2
    assert [item.get("call_id") or item.get("type") for item in tail] == [
        "reasoning", "c1", "c2", "c1", "c2"
    ]

    # End-to-end GrokLoopChatModel head compaction preserves parallel tool call batch
    with _with_langchain_stub() as (_SystemMessage, HumanMessage, AIMessage, ToolMessage):
        import grok_loop_kit
        GrokLoopChatModel = grok_loop_kit.GrokLoopChatModel

        poster, state = make_mock_poster(token_estimate_usage=True, compaction_array=True)
        model = GrokLoopChatModel(
            cost_policy="cliff-aware",
            cliff_tokens=4_000,
            cliff_margin_tokens=400,
            compact_every=50,
            compact_at_tokens=50_000,
            min_compacted_tokens=100,
            poster=poster,
        )
        model.invoke([
            HumanMessage("H" * 14_000),
            AIMessage("A" * 2_000),
            AIMessage("", tool_calls=[
                {"id": "c1", "name": "weather", "args": {"city": "Tokyo"}},
                {"id": "c2", "name": "weather", "args": {"city": "Kyoto"}},
            ]),
            ToolMessage("18C sunny", tool_call_id="c1"),
            ToolMessage("20C clear", tool_call_id="c2"),
        ])
        assert model.total_compactions == 1
        sent = state["bodies"][-1]["input"]
        assert sent[0]["type"] == "compaction"
        assert any(i.get("type") == "function_call" and i.get("call_id") == "c1" for i in sent)
        assert any(i.get("type") == "function_call" and i.get("call_id") == "c2" for i in sent)
        assert any(i.get("type") == "function_call_output" and i.get("call_id") == "c1" for i in sent)
        assert any(i.get("type") == "function_call_output" and i.get("call_id") == "c2" for i in sent)
    print("OK: parallel tool-call split preserves all call/output pairs")


def test_invalid_cliff_aware_options():
    for kwargs in [
        {"cost_policy": "bogus"},
        {"cliff_tokens": 0},
        {"cliff_tokens": 1000, "cliff_margin_tokens": 1000},
        {"recall_check_mode": "nope"},
        {"max_pinned_invariant_chars": 20_000},
    ]:
        try:
            GrokLoopClient("test-key", **kwargs)
            raise AssertionError(f"expected ValueError for {kwargs}")
        except ValueError:
            pass
    print("OK: invalid cliff-aware options rejected")


def test_import_surface():
    from grok_loop_kit import AsyncGrokLoopClient as AGLC  # noqa: F401
    from grok_loop_kit import GrokLoopClient as GLC  # noqa: F401
    assert GLC is GrokLoopClient and AGLC is AsyncGrokLoopClient
    print("OK: import surface")


def test_reasoning_effort_none_allowed_on_non_47_models():
    poster, state = make_mock_poster()
    c43 = GrokLoopClient("test-key", model="grok-4.3", reasoning_effort="none", poster=poster)
    c43.send_message("hi")
    assert state["bodies"][-1]["reasoning"] == {"effort": "none"}

    c46 = GrokLoopClient("test-key", model="grok-4.6", poster=poster)
    c46.send_message("override", reasoning_effort="none")
    assert state["bodies"][-1]["reasoning"] == {"effort": "none"}

    for model_name in ("grok-4.7", "grok-4.7-2026-01"):
        try:
            GrokLoopClient("test-key", model=model_name, reasoning_effort="none")  # type: ignore[arg-type]
            raise AssertionError(f"expected ValueError for {model_name}")
        except ValueError as exc:
            assert "invalid reasoning_effort" in str(exc)
    print("OK: model-aware reasoning_effort='none'")


def test_http_date_retry_after_and_extra_body_guards():
    import email.utils
    import time as _time
    from datetime import datetime, timedelta, timezone

    poster, state = make_mock_poster()
    client = GrokLoopClient(
        "test-key",
        retry_base_ms=60_000,
        extra_body={"input": ["bad"], "stream": True, "temperature": 0.4},
        poster=poster,
    )
    past_date = email.utils.format_datetime(datetime.now(timezone.utc) - timedelta(seconds=5), usegmt=True)
    assert client._backoff_s(0, past_date) == 0.0
    future_date = email.utils.format_datetime(datetime.now(timezone.utc) + timedelta(seconds=3), usegmt=True)
    wait = client._backoff_s(0, future_date)
    assert 0.0 <= wait <= 4.0, wait

    client.send_message("preserve input", extra_body={"input": ["worse"], "stream": False})
    body = state["bodies"][-1]
    assert body["input"][0]["content"] == "preserve input"
    assert "stream" not in body
    assert body["temperature"] == 0.4

    seen_bodies = []

    def inspecting_stream(_base_url, _path, sbody, _api_key, _headers=None, _timeout=None):
        seen_bodies.append(sbody)
        yield {"type": "response.output_text.delta", "delta": "ok"}

    sclient = GrokLoopClient(
        "test-key",
        extra_body={"input": ["bad"], "stream": False},
        stream_poster=inspecting_stream,
    )
    sclient.stream_message("stream body check", extra_body={"stream": False})
    assert seen_bodies[0]["stream"] is True
    assert seen_bodies[0]["input"][-1]["content"] == "stream body check"
    _ = _time
    print("OK: HTTP-date Retry-After, extra_body guards, and stream:True for custom stream_poster")


def test_transactional_turn_rollback():
    # 1. send_message HTTP error rolls back transcript and turn counters
    calls = {"n": 0}

    def flaky_poster(base_url, path, body, api_key, headers=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("grok-loop-kit: POST /responses failed 400: bad")
        return {
            "id": f"r{calls['n']}", "object": "response", "status": "completed",
            "model": body["model"],
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

    client = GrokLoopClient("test-key", max_retries=0, poster=flaky_poster)
    client.send_message("first")
    snap = list(client.messages)
    try:
        client.send_message("second fails")
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert client.turn_count == 1
    assert client.turns_since_compact == 1
    assert client.messages == snap

    # 2. send_tool_outputs error rolls back
    p_tool, _ = make_mock_poster(emit_tool_call=True)
    tc = {"n": 0}

    def fail_tool_poster(base_url, path, body, api_key, headers=None, timeout=None):
        tc["n"] += 1
        if tc["n"] == 2:
            raise RuntimeError("grok-loop-kit: POST /responses failed 500: boom")
        return p_tool(base_url, path, body, api_key, headers, timeout)

    tclient = GrokLoopClient("test-key", max_retries=0, poster=fail_tool_poster)
    r1 = tclient.send_message("call tool")
    snap_t = list(tclient.messages)
    cid = tclient.get_tool_calls(r1.raw)[0]["call_id"]
    try:
        tclient.send_tool_outputs([{"call_id": cid, "output": "x"}])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert tclient.turn_count == 1
    assert tclient.messages == snap_t

    # 3. Pre-flight compaction failure rolls back
    def fail_compact(_b, path, _body, _k, _h=None, _t=None):
        if path == "/responses/compact":
            raise RuntimeError("compact exploded")
        raise AssertionError("should not call /responses")

    pclient = GrokLoopClient(
        "test-key", cost_policy="cliff-aware", cliff_tokens=100, cliff_margin_tokens=10, poster=fail_compact
    )
    try:
        pclient.send_message("x" * 1000)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert pclient.turn_count == 0
    assert pclient.turns_since_compact == 0
    assert pclient.total_compactions == 0
    assert pclient.messages == []

    # 4. stream_message SSE response.failed rolls back
    def failing_stream(*_args):
        yield {"type": "response.output_text.delta", "delta": "partial"}
        yield {"type": "response.failed", "response": {"error": {"message": "boom"}}}

    sclient = GrokLoopClient("test-key", stream_poster=failing_stream)
    try:
        sclient.stream_message("boom")
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "response.failed" in str(exc)
    assert sclient.turn_count == 0
    assert sclient.messages == []
    print("OK: transactional rollback across send/tool/preflight/stream")


def test_finalize_turn_includes_tools_in_token_estimate():
    compact_calls = {"n": 0}

    def no_usage_poster(_b, path, _body, _k, _h=None, _t=None):
        if path == "/responses/compact":
            compact_calls["n"] += 1
            return {"output": "[COMPACTED]", "usage": {"input_tokens": 1000, "output_tokens": 50}}
        return {
            "id": "r1", "object": "response", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
        }

    client = GrokLoopClient(
        "test-key",
        cost_policy="cliff-aware",
        cliff_tokens=50_000,
        compact_every=20,
        compact_at_tokens=500,
        expected_remaining_turns=10,
        min_compacted_tokens=50,
        poster=no_usage_poster,
    )
    big_tools = [{"type": "function", "name": "huge", "description": "d" * 3000, "parameters": {"type": "object"}}]
    client.send_message("short", tools=big_tools)
    assert compact_calls["n"] == 1
    print("OK: finalize_turn includes tools in token estimate")


def test_sse_crlf_eof_utf8_errors_and_tool_preservation():
    import http.server
    import json as _json
    import threading
    from grok_loop_kit.client import iter_sse_events

    # Unit check: split multi-byte UTF-8 + invalid byte replacement + split CR/LF + trailing EOF frame.
    good = 'data: {"type":"response.output_text.delta","delta":"café"}\r\n\r\n'.encode("utf-8")
    split_idx = good.index(b"\xc3") + 1
    chunks = [
        good[:split_idx],
        good[split_idx:],
        b'data: {"type":"response.output_text.delta","delta":"ok\xff"}\r',
        b'\n\r\n',
        b'data: {"type":"response.output_text.delta","delta":"!"}',
    ]
    events = list(iter_sse_events(chunks))
    assert [e["delta"] for e in events] == ["café", "ok\ufffd", "!"], events

    # Real HTTP E2E for CRLF stream without blank line, error events, and tool_call preservation.
    mode = {"current": "crlf"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("content-length") or 0)
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            m = mode["current"]
            if m == "crlf":
                self.wfile.write(b'data: {"type":"response.output_text.delta","delta":"hi "}\r\n\r\n')
                self.wfile.write(b'data: {"type":"response.output_text.delta","delta":"there\xff"}')
            elif m in ("response.failed", "response.incomplete", "error"):
                payload = {
                    "response.failed": {"type": "response.failed", "response": {"error": {"message": "boom"}}},
                    "response.incomplete": {"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"}}},
                    "error": {"type": "error", "error": {"message": "bad stream"}},
                }[m]
                self.wfile.write(f"data: {_json.dumps(payload)}\r\n\r\n".encode("utf-8"))
            elif m == "tool":
                self.wfile.write(
                    (
                        'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}\r\n\r\n'
                        'data: {"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":""}}\r\n\r\n'
                        'data: {"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\\"city\\":\\"Osaka\\"}"}\r\n\r\n'
                    ).encode("utf-8")
                )

        def log_message(self, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        c = GrokLoopClient("test-key", base_url=f"http://127.0.0.1:{port}/v1")
        tokens = []
        res = c.stream_message("crlf", on_token=tokens.append)
        assert "".join(tokens) == "hi there\ufffd"
        assert res.output[0]["content"][0]["text"] == "hi there\ufffd"

        for err_mode in ("response.failed", "response.incomplete", "error"):
            mode["current"] = err_mode
            before_turns = c.turn_count
            try:
                c.stream_message(err_mode)
                raise AssertionError(f"expected RuntimeError for {err_mode}")
            except RuntimeError as exc:
                assert err_mode in str(exc)
            assert c.turn_count == before_turns

        mode["current"] = "tool"
        tres = c.stream_message("tool")
        assert any(i.get("type") == "reasoning" and i.get("id") == "rs_1" for i in tres.output)
        calls = c.get_tool_calls(tres.raw)
        assert len(calls) == 1 and calls[0]["arguments"] == '{"city":"Osaka"}'
    finally:
        server.shutdown()
        server.server_close()
    print("OK: SSE CRLF, EOF flush, UTF-8 replace, error events, and tool preservation")


def test_langchain_streaming_isolation_and_prefix_cache():
    with _with_langchain_stub() as (_SystemMessage, HumanMessage, AIMessage, ToolMessage):
        import grok_loop_kit
        GrokLoopChatModel = grok_loop_kit.GrokLoopChatModel

        poster, state = make_mock_poster(compaction_array=True, token_estimate_usage=True)
        stream_poster, _ = make_stream_poster()
        model = GrokLoopChatModel(
            compact_every=8,
            compact_at_tokens=200,
            poster=poster,
            stream_poster=stream_poster,
        )

        # 1. bind_tools isolation with tool_choice
        m_a = model.bind_tools(
            [{"type": "function", "function": {"name": "tool_a", "parameters": {"type": "object"}}}],
            tool_choice="auto",
        )
        m_b = model.bind_tools(
            [{"type": "function", "function": {"name": "tool_b", "parameters": {"type": "object"}}}]
        )
        m_a.invoke([HumanMessage("a")])
        assert [t["name"] for t in state["bodies"][-1]["tools"]] == ["tool_a"]
        assert state["bodies"][-1]["tool_choice"] == "auto"
        m_b.invoke([HumanMessage("b")])
        assert [t["name"] for t in state["bodies"][-1]["tools"]] == ["tool_b"]
        assert "tool_choice" not in state["bodies"][-1]
        model.invoke([HumanMessage("plain")])
        assert "tools" not in state["bodies"][-1]

        # 2. Fixed mode uses split_preflight_compaction (keeps function_call + output paired)
        fp, fs = make_mock_poster(compaction_array=True)
        fmodel = GrokLoopChatModel(compact_every=1, poster=fp)
        fmodel.invoke([
            HumanMessage("u0"),
            AIMessage("a0"),
            AIMessage("", tool_calls=[{"id": "c1", "name": "get_weather", "args": {"city": "Tokyo"}}]),
            ToolMessage("18C sunny", tool_call_id="c1"),
        ])
        sent = fs["bodies"][-1]["input"]
        assert any(i.get("type") == "function_call" and i.get("call_id") == "c1" for i in sent)
        assert any(i.get("type") == "function_call_output" and i.get("call_id") == "c1" for i in sent)

        # 3. Prefix-hash cache across 12 turns and invalidation on divergence
        cp, cs = make_mock_poster(compaction_array=True, token_estimate_usage=True)
        cmodel = GrokLoopChatModel(compact_every=8, compact_at_tokens=250, poster=cp)
        hist = [HumanMessage("seed " + "x" * 1200)]
        hist.append(cmodel.invoke(hist))
        for t in range(2, 13):
            hist.append(HumanMessage(f"turn {t}"))
            hist.append(cmodel.invoke(hist))
        # Turn 2 compacts seed prefix, turn 8 compacts on schedule, turns 9-12 reuse cache.
        assert cs["compact"] == 2, cs["compact"]
        assert cs["bodies"][-1]["input"][0]["type"] == "compaction"
        cmodel.invoke([HumanMessage("diverged root"), AIMessage("diff"), HumanMessage("next")])
        assert cs["bodies"][-1]["input"][0]["content"] == "diverged root"

        # 4. Sync _stream and async _astream yield live token chunks + final metadata
        cb_tokens = []

        class _Cb:
            def on_llm_new_token(self, token):
                cb_tokens.append(token)

        chunks = list(m_a.stream([HumanMessage("stream sync")], run_manager=_Cb()))
        assert len(chunks) > 1
        assert "".join(c.content for c in chunks) == "streamed reply #1"
        assert "".join(cb_tokens) == "streamed reply #1"
        assert chunks[-1].response_metadata["_grokLoopKit"]["totalCompactions"] == 0

        async def run_astream():
            achunks = []
            async for ch in m_a.astream([HumanMessage("stream async")]):
                achunks.append(ch)
            assert len(achunks) > 1
            assert "".join(c.content for c in achunks) == "streamed reply #2"
            assert achunks[-1].usage_metadata["total_tokens"] > 0

        asyncio.run(run_astream())

        # 5. Non-streaming invoke must not emit on_llm_new_token; total_tokens falls back to in + out.
        no_tot_poster = lambda _b, _p, _body, _k, _h=None, _t=None: {
            "id": "nt", "object": "response", "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}],
            "usage": {"input_tokens": 40, "output_tokens": 15},
        }
        nt_tokens = []

        class _NtCb:
            def on_llm_new_token(self, token):
                nt_tokens.append(token)

        nt_model = GrokLoopChatModel(poster=no_tot_poster)
        nt_res = nt_model.invoke([HumanMessage("hi")], run_manager=_NtCb())
        assert nt_res.usage_metadata["total_tokens"] == 55
        assert nt_tokens == []
    print("OK: LangChain streaming, isolation, fixed-mode pairing, and prefix cache")


if __name__ == "__main__":
    for fn in [
        test_import_surface,
        test_20_turn_loop_compacts_at_8_and_16,
        test_verbatim_compaction_items,
        test_tool_round_trip,
        test_token_budget_triggers_compaction,
        test_retry_then_success,
        test_gives_up_after_max_retries,
        test_on_compact_hook,
        test_stream_message,
        test_stream_compacts_on_schedule,
        test_async_client,
        test_refusal_surfaced,
        test_reasoning_preserved,
        test_extra_body_merged,
        test_state_round_trip,
        test_reset,
        test_default_model_and_reasoning_effort,
        test_guarded_langchain_import_error,
        test_langchain_chat_model_loop,
        test_stream_http_error_raises_runtime_error,
        test_real_langchain_core_if_installed,
        test_cliff_aware_prevents_200k_crossing,
        test_cliff_aware_huge_single_tool_output_and_head_pairing,
        test_cliff_aware_premature_skip_and_worthwhile_compaction,
        test_pinned_invariants_caps_survival_and_recall_warnings,
        test_async_and_langchain_cliff_aware_parity,
        test_split_preflight_parallel_tool_calls_with_pending_count_1,
        test_invalid_cliff_aware_options,
        test_reasoning_effort_none_allowed_on_non_47_models,
        test_http_date_retry_after_and_extra_body_guards,
        test_transactional_turn_rollback,
        test_finalize_turn_includes_tools_in_token_estimate,
        test_sse_crlf_eof_utf8_errors_and_tool_preservation,
        test_langchain_streaming_isolation_and_prefix_cache,
    ]:
        fn()
    print("\nAll Python acceptance tests passed.")
