# Secure Voice Agent Platform

An agentic assistant built for a patient pre/post-procedure use case: answers
prep-instruction questions grounded in real source documents, checks and
books appointment slots, and enforces a strict safety boundary against
giving medical advice. Built on a domain-config architecture so the same
agent framework can be reconfigured for other domains without touching
the core logic.

## What it does

- Answers questions about procedure prep (fasting rules, what to bring,
  recovery timelines) using retrieval-augmented generation over real,
  cited medical sources (MedlinePlus, Stanford Health Care, ASA)
- Searches the web for anything outside its knowledge base
- Checks appointment availability and books slots — a real multi-step
  tool-calling workflow, not a single Q&A turn
- Refuses to give medical advice or interpret symptoms, by design —
  enforced via a system-level safety boundary, not a prompt suggestion
- Runs on either the Anthropic API or a fully local model (Ollama), switchable
  with one environment variable

## Architecture

- **Agent orchestration**: LangGraph, with a looping tool-call graph
  (`agent → tools → agent → ...`) and a safety cap against runaway loops
- **RAG**: Qdrant (hybrid dense retrieval), sentence-aware chunking,
  `sentence-transformers` embeddings
- **LLM**: Anthropic Claude (primary) or a local model via Ollama's
  OpenAI-compatible API (`LLM_PROVIDER=local`)
- **Scheduling**: mock calendar backend standing in for a real EHR/booking
  system integration
- **Domain config**: all domain-specific behavior (knowledge base, tool
  set, safety rules, model choice) lives in one config file
  (`app/agent/domains.py`), decoupled from the framework code

Full design notes in [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # add your ANTHROPIC_API_KEY
```

Start Qdrant (dedicated instance for this project):

```bash
docker run -d --name qdrant-voice-agent -p 6433:6333 -p 6434:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

Fetch and index the knowledge base:

```bash
python -m app.rag.fetch_sources
python -m app.rag.clean_fetched
python -m app.rag.index
```

## Running

```bash
python -m app.main
```

To run on a local model instead of the Anthropic API:

```bash
ollama pull qwen2.5:7b
LLM_PROVIDER=local python -m app.main
```

## Testing

```bash
python -m tests.test_parse_response
```

## Disclaimer

The medical prep content indexed here is illustrative test data — original,
paraphrased summaries and cited real sources used to exercise the RAG
system, not verified medical guidance. Not for real clinical use without a
licensed, provider-verified content source.
