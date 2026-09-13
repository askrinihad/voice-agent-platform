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


def chat_context_to_our_messages(chat_ctx) -> list:
    """
    Converts LiveKit's ChatContext into our own internal Message format
    (see app/agent/state.py). Pure conversion logic, deliberately
    separated from the Agent class so it's testable without a real
    LiveKit session.
    """
    messages = []
    for item in chat_ctx.items:
        if item.role in ("user", "assistant"):
            messages.append({"role": item.role, "content": item.text_content})
    return messages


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
        our_messages = chat_context_to_our_messages(chat_ctx)

        result = await self._graph.ainvoke({
            "messages": our_messages,
            "domain": DOMAIN,
            "tool_call_count": 0,
            "post_check_retry_count": 0,
        })

        final_message = result["messages"][-1]
        return final_message["content"]


async def entrypoint(ctx: JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=WhisperSTT(),        # our own faster-whisper wrapper (app/voice/asr.py)
        tts=KokoroTTS(),         # our own Kokoro wrapper (app/voice/tts.py)
        vad=silero.VAD.load(),   # LiveKit's standard, free, local VAD -- this is what
                                 # enables real interruption/barge-in, since it continuously
                                 # listens even while the agent is speaking, unlike our
                                 # earlier manual record->respond->speak loop
    )

    await session.start(
        agent=MedicalPrepAgent(),
        room=ctx.room,
    )


if __name__ == "__main__":
    load_dotenv()  # reads .env in the current directory -- LIVEKIT_URL/API_KEY/API_SECRET
    agents.cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))