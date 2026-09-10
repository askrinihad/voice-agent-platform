# Secure Voice Agent Platform — architecture & tech stack

## Pipeline (top to bottom)
1. **Voice input** — Whisper (ASR) transcribes speech, via LiveKit for real-time transport
2. **Security gateway (pre-check)** — prompt-injection heuristics + input validation, before the agent sees anything
3. **LangGraph agent** — decides: answer directly, or call a tool (built in Step 1-2, in progress)
4. **Tools** — RAG (Qdrant hybrid retrieval + reranker), web search, other APIs
5. **Security gateway (post-check)** — output validation: PII leakage check, hallucination/faithfulness check (RAGAS)
6. **Voice output** — Piper/Coqui TTS synthesizes the reply

**Observability** (OpenTelemetry → Prometheus/Grafana) wraps every stage — not a pipeline step, a layer watching all of them.

## Tech stack, and why (reuse over reinvention)
- **RAG / vector DB**: reuse the Qdrant setup from `guarded-agentic-rag` rather than standing up a second vector DB
- **LLM serving/routing**: reuse the routing logic from `llm-gateway` (Anthropic API primary, local vLLM-on-Mac fallback) instead of duplicating cost/latency routing here
- **Observability**: reuse the Prometheus/Grafana stack from `llm-gateway` — one dashboard for both projects
- **Security gateway**: custom-built (pre and post) — no mature off-the-shelf tool for this yet, and it's the most novel/interesting engineering work in this project
- **Deployment**: Docker locally first, GCP (Cloud Run or GKE) last, to avoid burning the $300 GCP trial credit on infra that isn't proven yet

## Build order (already decided, confirmed here for reference)
1. Core agent loop (LangGraph, text-only) — done, Step 1
2. Real LLM tool-calling — in progress, Step 2
3. RAG (Qdrant hybrid retrieval)
4. Security gateway (pre + post)
5. Evaluation harness (RAGAS + agent metrics)
6. Observability (OpenTelemetry + Prometheus/Grafana)
7. Voice interface (Whisper, LiveKit, TTS)
8. GCP deployment

Voice comes late on purpose: proving the agent's logic works via text first avoids debugging two unreliable layers (agent reasoning + real-time audio) at once.
