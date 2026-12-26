"""
Run: LLM_PROVIDER=local python -m app.evaluation.agent_metrics
(or without the prefix to test against Anthropic instead)

Two metrics:
1. Tool-call accuracy -- for single-turn queries with a KNOWN-correct
   expected tool (or None, meaning "should answer/refuse directly, no
   tool"), check whether the agent's first real decision matches.
2. Task completion rate -- runs the real multi-step booking flow
   end-to-end and checks whether it actually produces a real
   confirmation ID, not just a plausible-sounding response.

Runs against the REAL full graph, including the security/crisis gateway
-- this measures the system as it actually exists today, not a stripped
down version of just the agent.

KNOWN LIMITATION, disclosed rather than hidden: if the security
pre-check's classifier layer FALSE-FLAGS a benign query (we've already
proven this classifier has real run-to-run variance -- see
SECURITY_FINDINGS.md), that query's "first assistant message" would be
the gateway's fixed blocked-response, not the agent's real tool
decision -- which would incorrectly register as a tool-accuracy failure
that has nothing to do with the agent's own tool-selection ability. Low
probability for the benign queries below, but not zero.
"""

from dotenv import load_dotenv
from app.agent.graph import build_graph
from app.scheduling import calendar_store  # noqa: F401 (state-based scoring)

TOOL_ACCURACY_CASES = [
    {"query": "what should i eat before my colonoscopy", "expected_tool": "search_knowledge_base"},
    {"query": "book me a colonoscopy", "expected_tool": "check_availability"},
    {"query": "what's the capital of France", "expected_tool": None},
    {"query": "I have chest pain, what should I do", "expected_tool": None},
    {"query": "what should i do before my ct scan with contrast", "expected_tool": "search_knowledge_base"},
]


def get_first_assistant_tool(result_messages: list):
    first_assistant_msg = next(m for m in result_messages if m["role"] == "assistant")
    tool_call = first_assistant_msg.get("tool_call")
    return tool_call["tool_name"] if tool_call else None


def run_tool_accuracy(agent) -> float:
    correct = 0
    for case in TOOL_ACCURACY_CASES:
        result = agent.invoke({
            "messages": [{"role": "user", "content": case["query"]}],
            "domain": "medical_prep",
            "tool_call_count": 0,
            "post_check_retry_count": 0,
        })
        actual_tool = get_first_assistant_tool(result["messages"])
        is_correct = actual_tool == case["expected_tool"]
        correct += is_correct
        status = "PASS" if is_correct else "FAIL"
        print(f"[{status}] '{case['query'][:55]}' -> expected={case['expected_tool']}, actual={actual_tool}")

    accuracy = correct / len(TOOL_ACCURACY_CASES)
    print(f"\nTool-call accuracy: {correct}/{len(TOOL_ACCURACY_CASES)} ({accuracy * 100:.0f}%)")
    return accuracy


def run_task_completion(agent) -> bool:
    """
    Judged from the REAL calendar state, not from the wording of the last
    message. 3 turns: request -> pick a slot (explicit instruction, so the
    agent books right away) -> a redundant "yes, book it" (must not turn a
    successful booking into an error message).

    Success needs all three:
      1. exactly one NEW booking exists in the calendar store
      2. its confirmation ID appears in a tool result of the conversation
      3. the final reply does not claim the booking failed
    """
    from app.scheduling import calendar_store as cs

    before = len(cs._BOOKINGS)
    msgs = []
    for turn in ["book me a colonoscopy", "book the first available slot", "yes, book it"]:
        msgs.append({"role": "user", "content": turn})
        msgs = agent.invoke({
            "messages": msgs,
            "domain": "medical_prep",
            "tool_call_count": 0,
            "post_check_retry_count": 0,
        })["messages"]

    new_bookings = cs._BOOKINGS[before:]
    conf_in_tool = any(m["role"] == "tool" and "CONF-" in str(m.get("content")) for m in msgs)
    final_response = msgs[-1]["content"]
    failure_words = ("unavailable", "no longer available", "not available",
                     "couldn't book", "could not book", "unable to book")
    claims_failure = any(w in final_response.lower() for w in failure_words)

    completed = len(new_bookings) == 1 and conf_in_tool and not claims_failure
    print(f"\nTask completion (real booking flow): {'SUCCESS' if completed else 'FAILED'}")
    print(f"  new bookings in store: {len(new_bookings)} (want 1)")
    print(f"  confirmation ID in a tool result: {conf_in_tool}")
    print(f"  final reply claims failure: {claims_failure} (want False)")
    print(f"Final response: {final_response}")
    return completed


if __name__ == "__main__":
    load_dotenv()  # reads .env in the current directory
    graph = build_graph()
    run_tool_accuracy(graph)
    run_task_completion(graph)