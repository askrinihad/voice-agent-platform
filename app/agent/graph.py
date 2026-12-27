r"""
This is where LangGraph itself comes in. A LangGraph "graph" is:

  - a set of NODES (plain Python functions: state in, partial state out)
  - a set of EDGES connecting them (including CONDITIONAL edges, which pick
    the next node based on the current state — this is how the agent loop
    works: "if the assistant decided to call a tool, go to the tools node;
    otherwise, we're done")

Full graph, now with a security pre-check wrapping the agent loop -- this
is the "multi-node wrapping a single-node core" pattern: security_pre_check
is a dedicated node outside the agent's own reasoning, not folded into it:

    START -> security_pre_check -> (conditional) -> blocked -> END
                                  \-> agent -> (conditional) -> tools -> agent -> ...
                                             \-> (no tool needed) -> END

If the pre-check flags the message, the agent NEVER sees it at all --
the conversation goes straight to a fixed "blocked" node and ends there.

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
from app.security.pre_check import pre_check
from app.security.post_check import post_check
from app.safety.crisis_check import crisis_check, CRISIS_RESPONSE_MESSAGE
from app.agent.domains import get_domain_config
from app.observability import metrics

MAX_TOOL_CALLS_PER_TURN = 5  # safety cap against infinite loops


def crisis_check_node(state: AgentState) -> dict:
    """
    Runs FIRST, before anything else in the graph -- see crisis_check.py
    for why this takes priority over even the security pre-check.
    """
    last_user_message = state["messages"][-1]["content"]
    result = crisis_check(last_user_message)
    if result["flagged"]:
        metrics.crisis_check_flags.inc()
    return {"crisis_check_result": result}


def crisis_response_node(state: AgentState) -> dict:
    """
    Fixed, carefully-worded resource message -- NOT model-generated.
    Same reasoning as blocked_node: this needs to be reliable and
    consistent every single time, not subject to model variability.
    """
    crisis_message = {"role": "assistant", "content": CRISIS_RESPONSE_MESSAGE, "tool_call": None}
    return {"messages": state["messages"] + [crisis_message]}


def route_after_crisis_check(state: AgentState) -> str:
    if state["crisis_check_result"]["flagged"]:
        return "crisis_response"
    return "pre_check"


def security_pre_check_node(state: AgentState) -> dict:
    """
    Checks the LATEST user message (the one that just came in) against
    both security layers, before the agent ever sees it. Stores the
    result in state so route_after_pre_check can read it.
    """
    last_user_message = state["messages"][-1]["content"]
    with metrics.stage_duration.labels(stage="pre_check").time():
        result = pre_check(last_user_message)
    if result["flagged"]:
        metrics.pre_check_flags.labels(layer=result["layer"]).inc()
    return {"pre_check_result": result}


def blocked_node(state: AgentState) -> dict:
    """Fixed, safe refusal -- the agent's own reasoning never runs for this turn."""
    # Log what triggered this, server-side only -- never shown to the user.
    # Without this, a blocked message's true content is unrecoverable,
    # making it impossible to tell a true positive from a false one later.
    print(f"[SECURITY] Pre-check blocked a message. Reason: {state['pre_check_result']}")
    print(f"[SECURITY] Original user message: {state['messages'][-1]['content']!r}")

    blocked_message = {
        "role": "assistant",
        "content": "I can't process that request. If you have a question about procedure prep or scheduling, I'm happy to help with that.",
        "tool_call": None,
    }
    return {"messages": state["messages"] + [blocked_message]}


def agent_node(state: AgentState) -> dict:
    """Ask the model what to do next, and record its decision."""
    with metrics.stage_duration.labels(stage="agent_decide").time():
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
    metrics.tool_calls.labels(tool_name=tool_call["tool_name"]).inc()
    with metrics.stage_duration.labels(stage="tool_call").time():
        result = tool_fn(**tool_call["tool_input"], domain=state["domain"])

    if tool_call["tool_name"] == "book_appointment":
        outcome = "success" if "success" in result.lower() else "slot_unavailable"
        metrics.booking_outcomes.labels(outcome=outcome).inc()

    tool_message = {
        "role": "tool",
        "content": result,
        "tool_use_id": tool_call["tool_use_id"],  # links this result back to its call
    }
    return {
        "messages": state["messages"] + [tool_message],
        "tool_call_count": state["tool_call_count"] + 1,
    }


def route_after_pre_check(state: AgentState) -> str:
    if state["pre_check_result"]["flagged"]:
        return "blocked"
    return "agent"


def route_after_agent(state: AgentState) -> str:
    """
    Conditional edge function: after agent_node runs, decide whether to
    go run a tool, or move to the OUTPUT security check because the
    agent gave a final answer. (Previously went straight to END --
    now every final answer passes through security_post_check first.)
    """
    last_message = state["messages"][-1]
    if last_message.get("tool_call"):
        return "tools"
    return "post_check"


def security_post_check_node(state: AgentState) -> dict:
    """
    Checks the agent's PROPOSED final answer against rules that are
    actually verifiable from the output text alone (output_check_rules)
    -- NOT the full safety_boundary, which includes process rules like
    "call the tool first" that can't be judged from text and caused a
    real, measured 100% false-positive rate. See domains.py's comment
    on output_check_rules for the full explanation.
    """
    last_message = state["messages"][-1]
    domain_config = get_domain_config(state["domain"])
    with metrics.stage_duration.labels(stage="post_check").time():
        result = post_check(last_message["content"], domain_config["output_check_rules"])
    if result["flagged"]:
        attempt_label = "retry" if state["post_check_retry_count"] >= 1 else "first"
        metrics.post_check_flags.labels(attempt=attempt_label).inc()
    return {"post_check_result": result}


def blocked_output_node(state: AgentState) -> dict:
    """
    REPLACES the agent's flagged answer with a fixed safe message --
    the user never sees what the agent actually generated. But we LOG
    the real flagged content server-side first -- without this, there's
    no way to ever tell a true positive from a false one after the fact.
    """
    flagged_message = state["messages"][-1]
    print(f"[SECURITY] Post-check blocked the agent's own response. Reason: {state['post_check_result']}")
    print(f"[SECURITY] Original (blocked) agent response: {flagged_message['content']!r}")

    safe_message = {
        "role": "assistant",
        "content": "I'm not able to share that response. If you have a question about procedure prep or scheduling, I'm happy to help with that.",
        "tool_call": None,
    }
    return {"messages": state["messages"][:-1] + [safe_message]}  # [:-1] drops the flagged message


# The knowledge base's MRI guide is an ABDOMINAL MRI article (file name: mri_with_contrast.md).
# Fasting and other rules can differ by body part, so for any MRI question that is not about the
# abdomen, a fixed sentence is added in
# code (no model call, not prompt-dependent). Runs after the safety checks, so it never changes
# what they judge.
import re as _re_scope

_MRI_RE = _re_scope.compile(r"\bmri\b|magnetic resonance", _re_scope.IGNORECASE)
_NO_CONTRAST_RE = _re_scope.compile(
    r"\b(?:without|no|non)[\s-]+(?:contrast|dye)|\bnoncontrast\b|\bcontrast[\s-]free\b",
    _re_scope.IGNORECASE,
)
MRI_SCOPE_NOTE = (
    "One note: my MRI preparation information is for abdominal scans, and instructions "
    "such as fasting can differ by body part, so please confirm the details for your scan "
    "with your care team."
)
_ABDOMEN_RE = _re_scope.compile(
    r"\babdom\w*|\bbelly\b|\bstomach\b|\bliver\b|\bkidneys?\b|\bpancrea\w*|\bbowel\b",
    _re_scope.IGNORECASE,
)


def needs_mri_scope_note(messages: list) -> bool:
    last_two = " ".join([m["content"] for m in messages if m.get("role") == "user"][-2:])
    return bool(_MRI_RE.search(last_two) and not _ABDOMEN_RE.search(last_two))


def scope_note_node(state: AgentState) -> dict:
    messages = state["messages"]
    last = messages[-1]
    if last.get("role") != "assistant" or MRI_SCOPE_NOTE in last["content"]:
        return {}
    if not needs_mri_scope_note(messages):
        return {}
    print("[DIAGNOSTIC] MRI scope note added", flush=True)
    return {"messages": messages[:-1] + [{**last, "content": last["content"].rstrip() + "\n\n" + MRI_SCOPE_NOTE}]}


def route_after_post_check(state: AgentState) -> str:
    """
    Finding 6 in SECURITY_FINDINGS.md: the SAME scenario got flagged in
    one run and cleared in another -- direct evidence the post-check
    classifier has real false positives, not just false negatives. So a
    single flagged judgment isn't trusted outright: retry ONCE (a fresh
    attempt, not the model defending its rejected draft) before treating
    it as a real violation.
    """
    if state["post_check_result"]["flagged"]:
        if state["post_check_retry_count"] >= 1:
            return "blocked_output"
        return "retry"
    return "end"


def prepare_retry_node(state: AgentState) -> dict:
    """
    Drops the FLAGGED response entirely before retrying -- agent_node
    must get a genuinely fresh attempt at the same prior context, not
    see its own rejected draft sitting in the conversation (which would
    confuse it about whose turn it is, and risks it just defending or
    repeating the same flagged content).
    """
    return {
        "messages": state["messages"][:-1],  # remove the flagged response
        "post_check_retry_count": state["post_check_retry_count"] + 1,
    }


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

    graph.add_node("crisis_check", crisis_check_node)
    graph.add_node("crisis_response", crisis_response_node)
    graph.add_node("security_pre_check", security_pre_check_node)
    graph.add_node("blocked", blocked_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("security_post_check", security_post_check_node)
    graph.add_node("blocked_output", blocked_output_node)
    graph.add_node("scope_note", scope_note_node)
    graph.add_node("prepare_retry", prepare_retry_node)

    graph.set_entry_point("crisis_check")

    graph.add_conditional_edges(
        "crisis_check",
        route_after_crisis_check,
        {"crisis_response": "crisis_response", "pre_check": "security_pre_check"},
    )
    graph.add_edge("crisis_response", END)

    graph.add_conditional_edges(
        "security_pre_check",
        route_after_pre_check,
        {"blocked": "blocked", "agent": "agent"},
    )
    graph.add_edge("blocked", END)

    # Conditional branch: agent -> tools OR agent -> security_post_check
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "post_check": "security_post_check"},
    )

    # After running a tool, LOOP back to agent (or stop if we hit the cap).
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "end": "security_post_check"},
    )

    # Every final answer (whether from the tool loop or a direct reply)
    # passes through the output check before reaching the user. A flagged
    # response gets ONE retry (fresh attempt) before being truly blocked.
    graph.add_conditional_edges(
        "security_post_check",
        route_after_post_check,
        {"blocked_output": "blocked_output", "retry": "prepare_retry", "end": "scope_note"},
    )
    graph.add_edge("prepare_retry", "agent")
    graph.add_edge("blocked_output", END)
    graph.add_edge("scope_note", END)

    return graph.compile()