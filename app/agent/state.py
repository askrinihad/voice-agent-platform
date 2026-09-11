"""
LangGraph agents are built around a *shared state* object that gets passed
between every node in the graph. Each node reads the state, does something,
and returns a (partial) update to it. LangGraph merges that update back in.

Think of it like a whiteboard that every step of the conversation can read
from and write to — instead of each function passing arguments to the next
function directly, everything goes through this shared object.

For a simple chat agent, the state is basically "the conversation so far."
"""

from typing import TypedDict, Literal, Optional
from typing_extensions import NotRequired


class ToolCall(TypedDict):
    """Represents the agent's decision to call a specific tool."""
    tool_use_id: str  # Anthropic's own ID for this specific call -- required
                       # to link a tool RESULT back to the call that requested
                       # it, when we send the result back in the next request.
    tool_name: str
    tool_input: dict  # arbitrary keyword arguments for the tool, e.g.
                       # {"procedure": "colonoscopy", "slot": "2026-09-15T09:00:00"}


class Message(TypedDict):
    role: Literal["user", "assistant", "tool"]
    content: str
    # Only present on assistant messages that decided to call a tool
    tool_call: NotRequired[Optional[ToolCall]]
    # Only present on "tool" role messages -- links this result back to
    # the specific call that requested it (Anthropic requires this when
    # the result is sent back in the next API request).
    tool_use_id: NotRequired[str]


class AgentState(TypedDict):
    """
    The full state passed between nodes.

    messages: the running conversation history (user turns, assistant turns,
              and tool-result turns all live here in order).
    domain:   which domain config this conversation runs under (e.g.
              "medical_prep", "ml_interview_prep") -- see domains.py.
              Set once at the start of a conversation, read by every node
              that needs domain-specific behavior (tool descriptions,
              safety boundary, which knowledge base to search).
    tool_call_count: how many tool calls have happened so far THIS turn.
              Used as a safety limit so a multi-step tool loop (e.g.
              check_availability -> book_appointment) can't run forever
              if something goes wrong.
    """
    messages: list[Message]
    domain: str
    tool_call_count: int
    pre_check_result: dict  # set by security_pre_check_node each turn
    post_check_result: dict  # set by security_post_check_node each turn
    post_check_retry_count: int  # how many times we've retried after a flagged response, this turn
    crisis_check_result: dict  # set by crisis_check_node each turn