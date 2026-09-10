# Secure Voice Agent Platform — build log

## Step 1: core agent loop (done)

What exists right now:
- `app/agent/state.py` — the shared state (conversation history) passed between graph nodes
- `app/agent/tools.py` — one stub tool, `search_knowledge_base`
- `app/agent/llm.py` — a **fake** decision-maker (keyword rules, no API key needed) standing in for a real LLM
- `app/agent/graph.py` — the actual LangGraph wiring: nodes + conditional edges
- `app/main.py` — CLI to run it and watch the control flow

### Run it
```bash
pip install -r requirements.txt
python -m app.main
```
Type something with "search" or "find" in it → watch it take the
`agent -> tools -> summarize -> end` path. Type anything else → watch it
take the `agent -> end` path directly.

### Why build it this way
The whole point of Step 1 is to separate two concerns that are usually
tangled together when people first build agents:
1. **The control flow** (when do we call a tool? what happens to the result?)
2. **The intelligence** (which tool is actually right for this query?)

`llm.py` is deliberately dumb right now so you can watch (1) work correctly
in isolation, with zero API cost and zero non-determinism. Step 2 replaces
`llm.py`'s internals with a real model call — nothing else in the graph
needs to change, because the interface (`decide(state) -> Message`) stays
the same. That's the value of isolating it like this.

## Next: Step 2 — wire in a real LLM
We'll replace the keyword rules in `llm.py` with an actual call to an LLM
(your choice: Anthropic/OpenAI API, or a locally-served model via vLLM,
matching what you're already doing in your LLM Gateway project) using real
tool-calling / structured output, so the model itself decides when to use
the knowledge base tool instead of us faking it with `if "search" in text`.
