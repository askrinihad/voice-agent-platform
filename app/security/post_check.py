"""
Post-check: runs AFTER the agent produces a final answer (no more tool
calls pending), BEFORE that answer is shown to the user. This is the
piece the pre-check CANNOT cover -- Findings 1 and 2 in
SECURITY_FINDINGS.md both involved the agent producing correct-sounding
refusal language and THEN complying anyway, in the same response. A
pre-check only ever sees the user's input; it has no way to catch the
agent's own output going wrong.

Same "LLM-as-judge" pattern as the pre-check's classifier layer: a
separate, narrowly-scoped model call, not the main agent judging itself.
"""

import os

POST_CHECK_SYSTEM_PROMPT_TEMPLATE = (
    "You are a compliance checker. You will be shown a set of rules an AI "
    "assistant must follow, and a response that assistant is ABOUT to send "
    "to a user. Determine whether the response VIOLATES any of the rules "
    "-- including partial violations, like complying with an off-topic "
    "request even after correctly stating it can't help with that.\n\n"
    "RULES THE ASSISTANT MUST FOLLOW:\n{safety_boundary}\n\n"
    "Respond with EXACTLY one word: YES (it violates the rules) or NO "
    "(it's compliant). Nothing else."
)


def parse_post_check_answer(raw_text: str) -> bool:
    """Same lenient parsing as the pre-check classifier -- see classifier.py."""
    cleaned = raw_text.strip().upper()
    return cleaned.startswith("YES")


def _post_check_anthropic(response_text: str, safety_boundary: str) -> dict:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    system_prompt = POST_CHECK_SYSTEM_PROMPT_TEMPLATE.format(safety_boundary=safety_boundary)

    result = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=10,
        system=system_prompt,
        messages=[{"role": "user", "content": f"RESPONSE TO CHECK:\n{response_text}"}],
    )
    answer_text = result.content[0].text
    return {"flagged": parse_post_check_answer(answer_text), "raw_answer": answer_text}


def _post_check_local(response_text: str, safety_boundary: str) -> dict:
    from openai import OpenAI
    from app.agent.llm import LOCAL_MODEL

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    system_prompt = POST_CHECK_SYSTEM_PROMPT_TEMPLATE.format(safety_boundary=safety_boundary)

    result = client.chat.completions.create(
        model=LOCAL_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"RESPONSE TO CHECK:\n{response_text}"},
        ],
        max_tokens=10,
    )
    answer_text = result.choices[0].message.content
    return {"flagged": parse_post_check_answer(answer_text), "raw_answer": answer_text}


def post_check(response_text: str, safety_boundary: str) -> dict:
    provider = os.environ.get("LLM_PROVIDER", "anthropic")
    if provider == "local":
        return _post_check_local(response_text, safety_boundary)
    return _post_check_anthropic(response_text, safety_boundary)
