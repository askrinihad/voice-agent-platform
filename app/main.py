"""
Run this to see the graph execute end to end:

    python -m app.main

Domain selection: AGENT_DOMAIN env var picks the domain when set (used
for deployment -- see ARCHITECTURE.md). With only one domain defined in
domains.py right now, it's auto-selected either way -- no prompt.
"""

import os
from app.agent.graph import build_graph
from app.agent.domains import DOMAINS
from app.observability.metrics import start_metrics_server, agent_turn_duration
from dotenv import load_dotenv

VOICE_OUTPUT_ENABLED = os.environ.get("VOICE_OUTPUT") == "1"
VOICE_INPUT_ENABLED = os.environ.get("VOICE_INPUT") == "1"


def choose_domain() -> str:
    env_domain = os.environ.get("AGENT_DOMAIN")
    if env_domain:
        if env_domain not in DOMAINS:
            available = ", ".join(DOMAINS.keys())
            raise ValueError(f"AGENT_DOMAIN='{env_domain}' is not a known domain. Available: {available}")
        return env_domain

    # No env var set. With exactly one domain defined, just use it --
    # no need to prompt for a choice that isn't really a choice.
    if len(DOMAINS) == 1:
        return next(iter(DOMAINS))

    # Only reached if you add a second domain later without deciding
    # how it should be selected -- falls back to asking interactively.
    domain_names = list(DOMAINS.keys())
    print("Available domains:")
    for i, name in enumerate(domain_names, start=1):
        print(f"  {i}. {name} — {DOMAINS[name]['display_name']}")

    choice = input(f"Pick a domain (1-{len(domain_names)}): ").strip()
    return domain_names[int(choice) - 1]


def main():
    load_dotenv()  # reads .env in the current directory, sets it as if you'd exported it
    start_metrics_server()  # exposes /metrics for your existing Prometheus to scrape
    agent = build_graph()

    if VOICE_OUTPUT_ENABLED:
        from app.voice.tts import _get_pipeline, speak, play_audio_file
        print("Loading TTS model (one-time, real cost paid now, not on your first message)...")
        _get_pipeline()  # pre-load HERE, at startup -- not on the first spoken reply
        print("TTS ready.\n")

    if VOICE_INPUT_ENABLED:
        from app.voice.asr import _get_model, record_audio, transcribe
        print("Loading ASR model (one-time, real cost paid now)...")
        _get_model()  # pre-load HERE too, same reasoning as TTS above
        print("ASR ready.\n")

    domain = choose_domain()
    print(f"\nRunning as: {DOMAINS[domain]['display_name']}")
    print("Ask anything; the model decides on its own whether to search the web.\n")

    # Conversation history accumulates ACROSS turns of this loop -- this
    # was a real bug before: every input started a brand new conversation,
    # so a follow-up like "yes" had no memory of what "yes" was replying to.
    conversation_messages = []

    while True:
        if VOICE_INPUT_ENABLED:
            input("Press Enter, then speak (pause when done)...")
            audio_path = record_audio()
            user_input = transcribe(audio_path).strip()
            print(f"You said: {user_input}")
        else:
            user_input = input("You: ").strip()

        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:  # empty input (just pressed Enter, or silence transcribed to nothing)
            continue        # -- ignore rather than sending a blank message through the pipeline

        conversation_messages.append({"role": "user", "content": user_input})

        # LangGraph's .invoke() runs the graph from the entry point to END,
        # threading `state` through every node we defined in graph.py.
        # "domain" rides along in state so every node can access it.
        # tool_call_count resets to 0 each turn -- it's a per-turn safety
        # cap (see graph.py), not a whole-conversation counter.
        with agent_turn_duration.time():  # records how long this whole turn took, for Grafana
            result = agent.invoke({
                "messages": conversation_messages,
                "domain": domain,
                "tool_call_count": 0,
                "post_check_retry_count": 0,
            })

        # Carry the FULL updated history (including tool calls/results
        # from this turn) forward into the next loop iteration.
        conversation_messages = result["messages"]

        # The final message in the returned state is the agent's reply.
        final_message = result["messages"][-1]
        print(f"Agent: {final_message['content']}\n")

        if VOICE_OUTPUT_ENABLED:
            audio_path = speak(final_message["content"])
            play_audio_file(audio_path)

        # Uncomment to see the full message history LangGraph built up:
        # import json; print(json.dumps(result["messages"], indent=2))


if __name__ == "__main__":
    main()