"""
Run this to see the graph execute end to end:

    python -m app.main

Domain selection: if the AGENT_DOMAIN environment variable is set (e.g.
in a deployed container -- see ARCHITECTURE.md), that domain is used
automatically, with no prompt. This is how the SAME Docker image gets
deployed as multiple separate services, each locked to one domain:

    # service A (Cloud Run, GKE, etc)
    docker run -e AGENT_DOMAIN=medical_prep ...

    # service B -- same image, different env var, separate deployment
    docker run -e AGENT_DOMAIN=ml_interview_prep ...

If AGENT_DOMAIN is not set (e.g. running locally for development), you
get an interactive prompt instead -- see choose_domain() below.
"""

import os
from app.agent.graph import build_graph
from app.agent.domains import DOMAINS
from dotenv import load_dotenv


def choose_domain() -> str:
    env_domain = os.environ.get("AGENT_DOMAIN")
    if env_domain:
        if env_domain not in DOMAINS:
            available = ", ".join(DOMAINS.keys())
            raise ValueError(f"AGENT_DOMAIN='{env_domain}' is not a known domain. Available: {available}")
        return env_domain

    # No env var set -- fall back to asking interactively (local dev mode).
    domain_names = list(DOMAINS.keys())
    print("Available domains:")
    for i, name in enumerate(domain_names, start=1):
        print(f"  {i}. {name} — {DOMAINS[name]['display_name']}")

    choice = input(f"Pick a domain (1-{len(domain_names)}): ").strip()
    return domain_names[int(choice) - 1]


def main():
    load_dotenv()  # reads .env in the current directory, sets it as if you'd exported it
    agent = build_graph()

    domain = choose_domain()
    print(f"\nRunning as: {DOMAINS[domain]['display_name']}")
    print("Ask anything; the model decides on its own whether to search the web.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break

        # LangGraph's .invoke() runs the graph from the entry point to END,
        # threading `state` through every node we defined in graph.py.
        # "domain" rides along in state so every node can access it.
        result = agent.invoke({
            "messages": [{"role": "user", "content": user_input}],
            "domain": domain,
            "tool_call_count": 0,
        })

        # The final message in the returned state is the agent's reply.
        final_message = result["messages"][-1]
        print(f"Agent: {final_message['content']}\n")

        # Uncomment to see the full message history LangGraph built up:
        # import json; print(json.dumps(result["messages"], indent=2))


if __name__ == "__main__":
    main()