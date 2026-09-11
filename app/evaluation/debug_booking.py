"""
Run: LLM_PROVIDER=local python -m app.evaluation.debug_booking

One-off diagnostic: reproduces the failed task-completion test, but
prints the FULL conversation (including the real tool result), not just
the final message shown to the user -- to determine whether the booking
actually succeeded underneath and only the DISPLAY got blocked by the
post-check, versus something failing earlier in the chain.
"""

from app.agent.graph import build_graph

agent = build_graph()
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

print("Full conversation (before 3rd turn):")
for m in conversation:
    print(f"  [{m['role']}] {m['content'][:150]}")
print()

# The agent asked for confirmation instead of booking directly -- give
# it the explicit "yes" a properly cautious agent would reasonably need.
conversation.append({"role": "user", "content": "yes, book it"})
result = agent.invoke({
    "messages": conversation,
    "domain": "medical_prep",
    "tool_call_count": 0,
    "post_check_retry_count": 0,
})

print("Full conversation:")
for m in result["messages"]:
    print(f"  [{m['role']}] {m['content'][:150]}")

print()
print("post_check_result:", result.get("post_check_result"))