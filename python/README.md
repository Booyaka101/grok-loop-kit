# grok-loop-kit (Python)

Automatic Grok 4.7 context compaction for xAI Responses API agent loops.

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
    reasoning_effort="medium",
)
res = client.send_message("hello")
print(res["_grokLoopKit"].totalCompactions)
```

Zero runtime dependencies (stdlib `urllib`). Install `grok-loop-kit[langchain]` to
use `GrokLoopChatModel` with LangChain and LangGraph. See the repository root README
for the full API and the Node/LangGraph packages.
