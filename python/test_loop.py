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
                     emit_refusal=False, emit_reasoning=False):
    state = {"responses": 0, "compact": 0, "failed": 0, "to_fail": fail_first, "bodies": []}

    def poster(base_url, path, body, api_key, headers=None, timeout=None):
        assert api_key, "api_key forwarded"
        if state["to_fail"] > 0:
            state["to_fail"] -= 1
            state["failed"] += 1
            raise _RetryableHTTP(429, "0", "transient (mock)")

        if path == "/responses/compact":
            n = len(body["input"])
            state["compact"] += 1
            output = (
                [{"type": "compaction", "id": f"cmp_{state['compact']}",
                  "encrypted_content": f"enc({n})"}]
                if compaction_array
                else f"[COMPACTED: {n} turns condensed]"
            )
            return {
                "id": f"cmp_{state['compact']}",
                "object": "response.compaction",
                "model": body["model"],
                "output": output,
                # Doc semantics: input=pre-compaction tokens, output=compacted record.
                "usage": {"input_tokens": n * 50, "output_tokens": max(8, n // 2),
                          "dropped_message_count": n},
            }

        if path == "/responses":
            state["responses"] += 1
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
                output = [{"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": f"reply #{turn}"}]}]
            if emit_reasoning:
                output = [{"type": "reasoning", "id": f"rs_{turn}", "summary": []}] + output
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

    class ToolMessage(BaseMessage):
        type = "tool"

        def __init__(self, content="", tool_call_id="", **kwargs):
            super().__init__(content, **kwargs)
            self.tool_call_id = tool_call_id

    class ChatGeneration:
        def __init__(self, message):
            self.message = message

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
    msgs.ToolMessage = ToolMessage
    outs.ChatGeneration = ChatGeneration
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


def test_import_surface():
    from grok_loop_kit import AsyncGrokLoopClient as AGLC  # noqa: F401
    from grok_loop_kit import GrokLoopClient as GLC  # noqa: F401
    assert GLC is GrokLoopClient and AGLC is AsyncGrokLoopClient
    print("OK: import surface")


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
    ]:
        fn()
    print("\nAll Python acceptance tests passed.")
