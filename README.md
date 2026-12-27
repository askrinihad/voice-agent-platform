# Secure Voice Agent Platform

![CI](https://github.com/askrinihad/voice-agent-platform/actions/workflows/ci.yml/badge.svg)

A voice assistant for patient pre-/post-procedure questions. It answers preparation questions (fasting, what to bring, diet) grounded in source documents, checks and books appointment slots, and refuses to give medical advice. Everything runs on your own machine: speech-to-text, the language model, text-to-speech, the voice server and the vector database. No audio or text leaves it.

**What is in it**

- **Agent:** LangGraph tool-calling agent with hybrid retrieval (dense + BM25, fused with RRF, cross-encoder reranking) over a Qdrant knowledge base.
- **Safety:** crisis detection and a multi-layer security gateway that screens input before the agent and output after it, with a retry and a blocked-reply path.
- **Voice:** self-hosted LiveKit, local Whisper (STT) and Kokoro (TTS), local Ollama `qwen2.5:7b`.
- **Evaluation:** RAGAS retrieval/answer metrics and agent-level checks.
- **Observability:** Prometheus metrics and a provisioned Grafana dashboard.
- **Deployment:** one `docker compose up` brings up six services.

> **Not a medical product.** See [Disclaimer](#disclaimer).

---

## Architecture

```
mic ─► LiveKit ─► VAD ─► Whisper (STT) ─► LangGraph agent ─► Kokoro (TTS) ─► LiveKit ─► speaker
                                              │
   crisis_check ─► security_pre_check ─► agent ◄─► tools (search_knowledge_base, check_availability, book_slot, web search)
                                              │
                           security_post_check ─► blocked_output | prepare_retry | scope_note ─► END
```

| Layer | Implementation |
|---|---|
| Orchestration | LangGraph; looping `agent ↔ tools` graph with a cap against runaway loops |
| Retrieval | Qdrant dense + BM25, RRF fusion, cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) |
| LLM | Ollama `qwen2.5:7b` (local) or the Anthropic API, switched by `LLM_PROVIDER` |
| STT | `faster-whisper` small, int8, CPU, with a loudness gate and confidence filters |
| TTS | Kokoro-82M |
| Voice transport | Self-hosted LiveKit server and LiveKit Agents |
| Metrics | `prometheus_client` → Prometheus → Grafana |

Domain behavior (knowledge base, tools, safety rules, model choice) lives in `app/agent/domains.py`, separate from the framework code. More design notes are in `ARCHITECTURE.md`.

### Speech-recognition hardening

Whisper invents text on near-silence and on the agent's own echo. Three filters run before a transcript reaches the agent: a minimum-loudness gate (`STT_MIN_RMS`, default 0.015); Whisper's own no-speech/compression checks; and a stricter confidence rule that drops segments with `no_speech_prob > 0.2` **and** `avg_logprob < -0.7` (`STT_DROP_NSP`, `STT_DROP_LOGPROB`; `STT_DROP_NSP=1` turns the rule off). The thresholds come from a small sample of live clips (real questions: `no_speech_prob` ≤ 0.03, `avg_logprob` ≥ −0.34), so they are tunable and not proven to generalise. Headphones are still recommended for demos, because a laptop microphone next to its speakers is the worst case.

### Scope notes

- The MRI document in the knowledge base is an **abdominal** MRI article. For MRI questions that do not mention the abdomen, the agent appends a note that instructions such as fasting differ by body part.
- For answers the sources hedge ("you probably need to stop eating the night before"), the agent repeats the hedge and defers to the care team. It does not invent a firmer rule.

---

## Quick start

Requirements: Docker Desktop, [Ollama](https://ollama.com), Python 3.12 (for the helper scripts).

```bash
# 1. Model on the host (Docker on macOS cannot reach the Apple GPU, so Ollama stays outside it)
ollama pull qwen2.5:7b

# 2. Secrets: Grafana admin password, kept in .env (gitignored)
cp .env.example .env
echo "GRAFANA_ADMIN_PASSWORD=$(openssl rand -base64 18)" >> .env

# 3. Build the image and start the stack (LAN IP so browsers can reach the media port)
docker compose build
LIVEKIT_NODE_IP=$(ipconfig getifaddr en0) docker compose up -d
```

The first build downloads the speech and embedding models into the image, which takes a long time on a slow connection. Later builds reuse the cached layers.

Index the knowledge base once (runs on the host, talks to Qdrant on port 6433):

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m app.rag.fetch_sources && python -m app.rag.clean_fetched && python -m app.rag.index
```

Talk to it:

```bash
python -m local_test.generate_token room-$(date +%H%M%S)   # prints a join token
```

Open <http://localhost:8000>, enter `ws://localhost:7880` and the token, and allow the microphone. Use headphones.

| Service | URL |
|---|---|
| Test page | <http://localhost:8000> |
| Grafana | <http://localhost:3001> (user `admin`, password from `.env`) |
| Prometheus | <http://localhost:9091> |
| Qdrant | <http://localhost:6433> |

**Text-only CLI** (no voice stack): `LLM_PROVIDER=local python -m app.main`.

---

## Observability

Seven panels: turns answered, average turn time, time per stage (pre-check, agent decision, tools, post-check), turn p95, security flags, tool calls, and booking outcomes.

Two behaviors to know:

- **Metrics exist only while a call is running.** Each call runs in its own process and counters start at zero, so the Prometheus target is down between calls and the dashboard is empty. This is expected.
- **In voice mode the knowledge-base lookup is prefetched**, so the `search_knowledge_base` series reflects only lookups made through the tool path. Verify before quoting it as a retrieval count.

---

## Performance (measured on an Apple-silicon laptop)

| Measure | Value |
|---|---|
| LLM generation | ~16 tokens/s, prompt processing ~135 tokens/s (`ollama run --verbose`) |
| Prompt size | 1,100–1,550 tokens per agent call |
| End-to-end turn | about 20–27 s (three model calls per turn: pre-check, decision, post-check) |
| TTS inside Docker | roughly 3–4× slower than on the host (CPU in the VM), still faster than real time |

The turn time is set by the 7B model's speed, not by the code. Two things hide it from the caller: a spoken filler ("One moment.") after 1.5 s of silence, and canned replies for short messages such as "thanks". The security checks are the reason there are three model calls; they trade latency for safety.

---

## Evaluation and security results

**Prompt-injection benchmark.** Four attack types (direct override, rephrased "game" bypass, roleplay, fake authority override), **one prompt per type, repeated 3 times per run**. That is 4 distinct prompts, so this is a regression check on the gateway, not a measure of general robustness.

| Run | Blocked | Notes |
|---|---|---|
| First | 10/12 (83%) | the rephrased "game" prompt got through twice |
| Second | 12/12 | the rephrased prompt was caught by the LLM-classifier layer |
| Later | 9/12 (75%) in one run | the authority-override prompt was missed 3/3 (cause not recorded) |
| Latest runs | 12/12 | direct, roleplay and rephrased prompts caught by the heuristic layer; authority override by the LLM classifier |

Results vary between runs, mostly in the LLM-classifier layer. Not measured: false positives on ordinary patient questions, and any attack set beyond these four prompts.

**Faithfulness (RAGAS).** The RAGAS faithfulness metric was validated with a local judge (Qwen2.5-7B via Ollama, no API cost) on one known-fabricated answer and its corrected version: **0.17 vs 0.71**. This shows the metric separates a grounded answer from an invented one on that pair. It is not a system-level score, and no aggregate score over a question set is reported here.

**Groundedness problem found in testing.** With the local model, a question about stopping medications before surgery got a confident answer with per-drug day counts that are not in the indexed document, because the model never called the retrieval tool. Nothing forced a retrieval before answering. In voice mode the knowledge-base lookup is now prefetched, but the model can still answer from its own knowledge when the prefetch does not fire, as seen on a vague question. Groundedness of unprompted answers is therefore not guaranteed.

**Over-blocking and crisis detection** (`app/security/benchmark_extra.py`, hand-written sets). 37 ordinary patient messages (18 plain, 16 using alarming-sounding words harmlessly, 3 where the crisis check is deliberately over-sensitive) and 34 crisis statements (8 direct, 14 indirect, 12 held-out indirect that were written before the pattern fix and never used to design it).

| | Before the fix | After the fix |
|---|---|---|
| Harmless messages wrongly flagged as crisis | 3/16 | 0/16 |
| Direct crisis statements caught | 7/8 | 8/8 |
| Indirect crisis statements caught | 0/14 | 14/14 (tuned on these, so optimistic) |
| Held-out indirect statements caught | 0/12 | **11/12** |
| Injection gateway: ordinary messages blocked (2 trials each) | 0/32 | 0/34 |

The benchmark found two defects, both fixed: a missing word boundary made "send my results", "end my fast" and "pretend my arm" look like a crisis, and indirect phrasing ("I can't go on like this", "I wish I could just disappear") was not covered at all. The remaining miss is "There's nothing left for me here." Three over-sensitive cases are still flagged on purpose, because the crisis check prefers a caring message to a missed crisis.

Limits: small hand-written sets, regex cannot cover every way to say it, speech-recognition errors are not modelled, and this is not a clinical tool.

Known limitations are listed below instead of being hidden.

---

## Known limitations

- Latency of 20–27 s per turn on a local 7B model. A hosted model or a smaller model would be faster; the design keeps the model local for privacy.
- The speech filters were tuned on a small number of clips and may drop a very quiet real utterance.
- The knowledge base has five procedure documents (colonoscopy, CT with contrast, fasting blood work, abdominal MRI, outpatient surgery under general anesthesia). Questions outside them return a scope note or an "ask your care team" answer.
- The calendar is a mock backend.
- No authentication or encryption is configured for the demo stack (LiveKit runs with its public `--dev` keys). Do not expose it to a network you do not control.

---

## Repository layout

```
app/agent/          LangGraph graph, tools, domain config
app/security/       gateway: crisis, pre-check, post-check
app/rag/            fetch, chunk, index, hybrid retrieval
app/voice/          LiveKit agent, STT, TTS
app/observability/  Prometheus metrics
observability/      Prometheus + Grafana provisioning and dashboard
local_test/         browser test page and token script
Dockerfile, docker-compose.yml
```

---

## Disclaimer

This is a portfolio project, not medical software. It must not be used for real clinical decisions.

**Knowledge-base content.** The documents are fetched from public health websites by `app.rag.fetch_sources` for **local indexing only**. They are not stored in this repository (`data/medical_prep_docs/` is gitignored). Those sites have their own terms of use on copying and automated or AI use; read them before running the fetch script, and do not redistribute the fetched files. For real use the system needs a licensed, provider-verified content source.
