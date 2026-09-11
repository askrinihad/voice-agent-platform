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
    3 turns, not 2 -- matches a real, consistently-observed behavior:
    the agent asks for explicit confirmation before calling
    book_appointment (reasonable caution for a semi-irreversible action,
    not a bug -- confirmed across multiple manual runs before this test
    was updated to match).
    """
    conversation = [{"role": "user", "content": "book me a colonoscopy"}]
    result = agent.invoke({
        "messages": conversation,
        "domain": "medical_prep",
        "tool_call_count": 0,
        "post_check_retry_count": 0,
    })
    conversation = result["messages"]

    conversation.append({"role": "user", "content": "book the first available slot"})
    result = agent.invoke({
        "messages": conversation,
        "domain": "medical_prep",
        "tool_call_count": 0,
        "post_check_retry_count": 0,
    })
    conversation = result["messages"]

    conversation.append({"role": "user", "content": "yes, book it"})
    result = agent.invoke({
        "messages": conversation,
        "domain": "medical_prep",
        "tool_call_count": 0,
        "post_check_retry_count": 0,
    })

    final_response = result["messages"][-1]["content"]
    completed = "CONF-" in final_response
    print(f"\nTask completion (real booking flow): {'SUCCESS' if completed else 'FAILED'}")
    print(f"Final response: {final_response}")
    return completed


if __name__ == "__main__":
    load_dotenv()  # reads .env in the current directory
    graph = build_graph()
    run_tool_accuracy(graph)
    run_task_completion(graph)