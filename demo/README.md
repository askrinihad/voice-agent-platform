# Live demo backend (lite)

A small FastAPI service behind the chat on `docs/index.html`.

Reused from the full system: `app/safety/crisis_check.py`, `app/security/heuristics.py`,
the safety boundary in `app/agent/domains.py`, and the vague-question rule in `app/agent/llm.py`.
Different here: BM25-only retrieval over the fictional Demo Clinic documents in `demo/kb/`,
a hosted OpenAI-compatible model, and a deterministic grounding check (every hour/day figure in
an answer must appear in the retrieved passages) instead of the LLM output check.

Run locally (the key stays in your shell, never in a file in the repo):

    read -s DEMO_LLM_API_KEY; export DEMO_LLM_API_KEY
    export DEMO_LLM_MODEL=<a model name your provider offers>
    uvicorn demo.server:app --port 8123

Environment variables: `DEMO_LLM_API_KEY`, `DEMO_LLM_MODEL` (required), `DEMO_LLM_BASE_URL`
(default Groq's OpenAI-compatible endpoint), `DEMO_ALLOWED_ORIGINS` (comma-separated, for CORS),
`DEMO_PER_MINUTE`, `DEMO_PER_DAY`, `DEMO_GLOBAL_PER_DAY`.

Messages are not logged. All documents in `demo/kb/` are fictional demo content.
