r"""
This is where LangGraph itself comes in. A LangGraph "graph" is:

  - a set of NODES (plain Python functions: state in, partial state out)
  - a set of EDGES connecting them (including CONDITIONAL edges, which pick
    the next node based on the current state — this is how the agent loop
    works: "if the assistant decided to call a tool, go to the tools node;
    otherwise, we're done")

Our graph now LOOPS -- this changed from Step 1's single-tool-call design,
because real workflows (like check_availability -> book_appointment) need
more than one tool call per turn:

    START -> agent -> (conditional) -> tools -> agent -> (conditional) -> ...
                    \-> (no tool needed) -> END

Each time "tools" runs, control goes BACK to "agent" -- which sees the
tool result in the conversation and decides again: call another tool, or
give the final answer. A tool_call_count safety limit (see state.py)
forces an end if something goes wrong and it never stops looping.

IMPORTANT: by default, when a node returns {"messages": [...]}, LangGraph
*replaces* the messages list with whatever you return — it does not
auto-append. So every node below reads the existing list and returns a NEW
list with its own message added on the end. (LangGraph supports an
`add_messages` reducer that auto-appends instead — we're doing it manually
here so the mechanics are fully visible.)
"""

from langgraph.graph import StateGraph, END

from app.agent.state import AgentState
from app.agent.llm import decide
from app.agent.tools import TOOL_REGISTRY

MAX_TOOL_CALLS_PER_TURN = 5  # safety cap against infinite loops


def agent_node(state: AgentState) -> dict:
    """Ask the model what to do next, and record its decision."""
    assistant_message = decide(state)
    return {"messages": state["messages"] + [assistant_message]}


def tools_node(state: AgentState) -> dict:
    """
    Look at the last message (which agent_node just added). If it requested
    a tool call, actually run that tool and append the result as a new
    'tool' message. tool_call["tool_input"] is now a DICT of named
    arguments (e.g. {"procedure": "colonoscopy", "slot": "..."}), so we
    unpack it with ** -- this lets each tool have its own distinct
    parameters instead of forcing everything into one string.
    """
    last_message = state["messages"][-1]
    tool_call = last_message["tool_call"]

    tool_fn = TOOL_REGISTRY[tool_call["tool_name"]]
    result = tool_fn(**tool_call["tool_input"], domain=state["domain"])

    tool_message = {"role": "tool", "content": result}
    return {
        "messages": state["messages"] + [tool_message],
        "tool_call_count": state["tool_call_count"] + 1,
    }


def route_after_agent(state: AgentState) -> str:
    """
    Conditional edge function: after agent_node runs, decide whether to
    go run a tool, or stop because the agent gave a final answer.
    """
    last_message = state["messages"][-1]
    if last_message.get("tool_call"):
        return "tools"
    return "end"


def route_after_tools(state: AgentState) -> str:
    """
    After a tool runs, ALWAYS loop back to the agent to decide what's
    next -- UNLESS we've hit the safety cap, in which case force a stop
    rather than looping forever.
    """
    if state["tool_call_count"] >= MAX_TOOL_CALLS_PER_TURN:
        return "end"
    return "agent"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.set_entry_point("agent")

    # Conditional branch: agent -> tools OR agent -> END
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "end": END},
    )

    # After running a tool, LOOP back to agent (or stop if we hit the cap).
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "end": END},
    )

    return graph.compile()