"""
Custom LiveKit Agent that plugs our EXISTING agent (security gateway,
RAG, tools, everything from Days 1-5) into LiveKit's real-time voice
transport -- this is what actually solves the barge-in/interruption
problem, since LiveKit continuously listens even while the agent
speaks, unlike our earlier manual record->respond->speak loop.

llm_node is the integration point: LiveKit handles all the real-time
audio/VAD/interruption complexity, and calls this method with the
conversation so far whenever it's our turn to respond -- we convert
that into our own message format, run our REAL graph (security gateway,
RAG, tools, everything), and hand back plain text.

Genuinely unverified beyond structural/API correctness and the parts
tested below -- this needs a real LiveKit server + real room + real
audio to fully test, none of which exist in the sandbox this was built in.
"""

import asyncio
import os
import time
import traceback

from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions
from livekit.agents import llm as lk_llm
from livekit.plugins import silero
from dotenv import load_dotenv

from app.agent.graph import build_graph
from app.agent.domains import DOMAINS
from app.voice.livekit_stt import WhisperSTT
from app.voice.livekit_tts import KokoroTTS

DOMAIN = next(iter(DOMAINS))  # single domain, matching main.py's auto-select behavior

# Barge-in (user can interrupt the agent) is the point of this agent, so it
# defaults ON. Set ALLOW_INTERRUPTIONS=0 to rule interruptions out while debugging.
ALLOW_INTERRUPTIONS = os.environ.get("ALLOW_INTERRUPTIONS", "1") == "1"


MAX_HISTORY_MESSAGES = 8

import re

# Turns that deserve NO reply: stop/wait words (the interruption already silenced the
# agent, so answering them just burns ~20s of compute and can speak after the user
# moved on) and pure backchannels. Deliberately NOT included: yes / no / okay -- those
# are real answers (booking confirmations).
_SILENT_TURN_RE = re.compile(
    r"^\W*(?:stop|wait|hold on|pause|one (?:second|moment)|just (?:a )?(?:second|moment|minute)"
    r"|mm+[\s-]*hm+|uh[\s-]*huh|mhm+|hm+|uh|um|ah|oh)\W*$",
    re.IGNORECASE,
)


def is_silent_turn(messages: list) -> bool:
    """True when the newest message is a user turn that needs no reply."""
    return bool(messages) and messages[-1]["role"] == "user" and bool(_SILENT_TURN_RE.match(messages[-1]["content"]))


def clean_history(messages: list) -> list:
    """Drop silent turns, then merge runs of consecutive user messages into one.
    Real testing: a burst of short fragments ("Hello." / "Logo is good." / ...) filled the
    8-message window and pushed the actual booking conversation out, so the agent
    forgot the procedure and asked for it again. A run of user messages counts as one."""
    kept = [m for m in messages if not (m["role"] == "user" and _SILENT_TURN_RE.match(m["content"]))]
    merged = []
    for m in kept:
        if merged and m["role"] == "user" and merged[-1]["role"] == "user":
            merged[-1] = {"role": "user", "content": merged[-1]["content"] + " " + m["content"]}
        else:
            merged.append(dict(m))
    return merged


def trim_history(messages: list, limit: int = MAX_HISTORY_MESSAGES) -> list:
    """
    Keep only the most recent messages. Every agent call re-reads the whole
    history, so an unbounded history makes every turn slower -- real testing
    showed ~28 messages in context, mostly hallucinated "Thank you." turns.
    Always starts on a user message: an answer with no question before it
    is meaningless context.
    """
    trimmed = messages[-limit:]
    while trimmed and trimmed[0]["role"] != "user":
        trimmed = trimmed[1:]
    return trimmed


_STAGES = ("pre_check", "agent_decide", "tool_call", "post_check")


def _stage_totals() -> dict:
    """Snapshot of the per-stage timing metrics the graph already records."""
    try:
        from prometheus_client import REGISTRY
    except Exception:
        return {}
    totals = {}
    for stage in _STAGES:
        labels = {"stage": stage}
        total = REGISTRY.get_sample_value("voice_agent_stage_duration_seconds_sum", labels) or 0.0
        count = REGISTRY.get_sample_value("voice_agent_stage_duration_seconds_count", labels) or 0.0
        totals[stage] = (total, count)
    return totals


def _format_stage_delta(before: dict, after: dict) -> str:
    parts = []
    for stage in _STAGES:
        if stage in before and stage in after:
            seconds = after[stage][0] - before[stage][0]
            calls = int(after[stage][1] - before[stage][1])
            if calls:
                parts.append(f"{stage} {seconds:.1f}s (x{calls})")
    return " | ".join(parts) or "no stage timings recorded"


def chat_context_to_our_messages(chat_ctx) -> list:
    """
    Converts LiveKit's ChatContext into our own internal Message format
    (see app/agent/state.py). Pure conversion logic, deliberately
    separated from the Agent class so it's testable without a real
    LiveKit session.

    chat_ctx.items is NOT only messages: a real session also puts items
    like AgentConfigUpdate in there, which have no .role. Real testing
    hit exactly that (AttributeError right after llm_node was called),
    so only items of type "message" are converted.
    """
    messages = []
    for item in chat_ctx.items:
        if getattr(item, "type", None) != "message":
            continue
        if item.role not in ("user", "assistant"):
            continue  # also skips LiveKit's own system/instructions message -- our graph has its own
        text = item.text_content
        if text:
            messages.append({"role": item.role, "content": text})
    return messages


class PlaceholderLLM(lk_llm.LLM):
    """
    LiveKit silently skips generating ANY reply when AgentSession has no
    llm configured -- llm_node is never even called, with no error or
    warning in the logs (see agent_activity.py: "skip response if no llm
    is set"). We override llm_node on the Agent, so this object's chat()
    is never actually used; it exists only so the session has *an* llm.
    """

    @property
    def model(self) -> str:
        return "voice-agent-graph"

    @property
    def provider(self) -> str:
        return "langgraph"

    def chat(self, *, chat_ctx, tools=None, **kwargs):
        raise NotImplementedError("PlaceholderLLM.chat should never be called; llm_node is overridden")


class MedicalPrepAgent(Agent):
    def __init__(self):
        # LiveKit's Agent base class requires SOME instructions string,
        # but our REAL rules live in domains.py's safety_boundary,
        # enforced inside our own graph -- this is just a placeholder
        # LiveKit itself doesn't actually use, since we override llm_node
        # entirely below rather than letting LiveKit call a default LLM.
        super().__init__(instructions="You are a helpful voice assistant.")
        self._graph = build_graph()

    async def llm_node(self, chat_ctx, tools, model_settings):
        started = time.perf_counter()
        stages_before = _stage_totals()
        print(f"[DIAGNOSTIC] llm_node WAS CALLED. chat_ctx has {len(chat_ctx.items)} items.", flush=True)

        raw_messages = chat_context_to_our_messages(chat_ctx)
        if is_silent_turn(raw_messages):
            print(f"[DIAGNOSTIC] silent turn {raw_messages[-1]['content']!r}: graph not run, no reply", flush=True)
            return ""
        our_messages = trim_history(clean_history(raw_messages))
        print(f"[DIAGNOSTIC] Converted messages: {our_messages}", flush=True)

        try:
            result = await self._graph.ainvoke({
                "messages": our_messages,
                "domain": DOMAIN,
                "tool_call_count": 0,
                "post_check_retry_count": 0,
            })
        except asyncio.CancelledError:
            print(
                f"[DIAGNOSTIC] llm_node CANCELLED after {time.perf_counter() - started:.1f}s "
                "(LiveKit dropped this reply, usually because a newer user turn arrived)",
                flush=True,
            )
            raise
        except Exception:
            print(f"[DIAGNOSTIC] graph.ainvoke() RAISED after {time.perf_counter() - started:.1f}s:", flush=True)
            traceback.print_exc()
            raise

        final_message = result["messages"][-1]
        print(
            f"[DIAGNOSTIC] graph.ainvoke() RETURNED after {time.perf_counter() - started:.1f}s. "
            f"Final message: {final_message}",
            flush=True,
        )
        print(f"[TIMING] {_format_stage_delta(stages_before, _stage_totals())}", flush=True)
        return final_message["content"]


def _warm_ollama():
    """
    Ollama unloads an idle model after about 5 minutes, and reloading a 7B model
    is slow. Called in a background thread the moment a user connects, so the
    reload overlaps with them speaking their first sentence.
    """
    if os.environ.get("LLM_PROVIDER", "anthropic") != "local":
        return
    started = time.perf_counter()
    try:
        from openai import OpenAI
        from app.agent.llm import LOCAL_MODEL

        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        client.chat.completions.create(
            model=LOCAL_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        print(f"[WARMUP] ollama {LOCAL_MODEL} ready in {time.perf_counter() - started:.1f}s", flush=True)
    except Exception as e:
        print(f"[WARMUP] ollama warm-up failed ({type(e).__name__}: {e}); the first turn will pay for it", flush=True)


def prewarm(proc):
    """
    Runs once in each worker process BEFORE a user connects, so the first turn
    does not pay for loading models. A step that fails is reported and skipped:
    that model then simply loads on first use, exactly as before.
    """
    started = time.perf_counter()

    def step(name, fn):
        t = time.perf_counter()
        try:
            fn()
            print(f"[WARMUP] {name}: {time.perf_counter() - t:.1f}s", flush=True)
        except Exception as e:
            print(f"[WARMUP] {name} FAILED ({type(e).__name__}: {e}); it will load on first use instead", flush=True)

    def warm_whisper():
        from app.voice.asr import _get_model
        _get_model()

    def warm_kokoro():
        from app.voice.tts import _get_pipeline
        # one tiny real synthesis, so the voice file and phonemizer load too
        for _ in _get_pipeline()("Hello.", voice="af_heart"):
            pass

    def warm_knowledge_base():
        from app.agent.tools import search_knowledge_base
        search_knowledge_base(query="warm up", domain=DOMAIN, top_k=1)

    step("speech-to-text model (Whisper)", warm_whisper)
    step("text-to-speech model (Kokoro)", warm_kokoro)
    step("knowledge base (embedding model + BM25 index)", warm_knowledge_base)
    print(f"[WARMUP] worker process ready after {time.perf_counter() - started:.1f}s", flush=True)


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    # Start reloading the local model now so it overlaps with the user's first sentence.
    # (Keep a reference to the task, or it can be garbage-collected mid-flight.)
    ctx.proc.userdata["ollama_warmup"] = asyncio.create_task(asyncio.to_thread(_warm_ollama))

    session = AgentSession(
        # One dict replaces the deprecated keyword arguments: LiveKit ignores them once
        # turn_handling is given, and removes them in v2.0.
        turn_handling={
            # Library default for max_delay is 2.5s. Transcripts arrive ~2s after
            # the user stops (VAD + Whisper), so 2.0 saves ~0.5s without cutting people off.
            "endpointing": {"min_delay": 0.3, "max_delay": 2.0},
            "interruption": {
                "enabled": ALLOW_INTERRUPTIONS,
                "mode": "vad",   # skip LiveKit's cloud adaptive detector (401s on every job when self-hosted)
            },
            "preemptive_generation": {"enabled": False},   # one pipeline run per confirmed turn, not up to 3 speculative ones
        },
        llm=PlaceholderLLM(),    # required, or LiveKit never calls llm_node (see PlaceholderLLM)
        stt=WhisperSTT(),        # our own faster-whisper wrapper (app/voice/asr.py)
        tts=KokoroTTS(),         # our own Kokoro wrapper (app/voice/tts.py)
        vad=silero.VAD.load(
            # Real testing showed the DEFAULT max_buffered_speech (60s!)
            # being hit repeatedly -- something in the room's ambient
            # audio was being misdetected as continuous speech, causing
            # Whisper to receive absurdly long buffers (up to a full
            # minute) full of mostly silence/noise, which made it
            # HALLUCINATE plausible-sounding but completely fabricated
            # text rather than correctly recognizing "no real speech
            # here." Tightened both values to force much shorter,
            # cleaner utterance boundaries matching real conversation.
            max_buffered_speech=15.0,       # was 60.0 -- hard cap, real utterances shouldn't need more
            min_silence_duration=0.4,        # was 0.55 -- react to pauses slightly faster
            activation_threshold=0.6,        # was 0.5 -- require clearer speech before counting as "active"
        ),
    )

    await session.start(
        agent=MedicalPrepAgent(),
        room=ctx.room,
    )


if __name__ == "__main__":
    load_dotenv()  # reads .env in the current directory -- LIVEKIT_URL/API_KEY/API_SECRET
    agents.cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint,
        prewarm_fnc=prewarm,
        num_idle_processes=1,              # keep one warmed process waiting (dev-mode default is 0)
        initialize_process_timeout=300.0,  # default is 10s; loading these models takes longer
    ))