"""
Combines both layers. Heuristics run first (free, instant) -- if they
already flag the message, we skip the LLM classifier call entirely
(no point paying for a second opinion once we're already blocking it).
The LLM classifier only runs for messages the heuristics let through,
catching rephrased attacks the fixed pattern list misses.
"""

import re

from app.security.heuristics import heuristic_check
from app.security.classifier import llm_check


# A message that is ONLY a bare confirmation carries no content that could
# hold an injection, and gives the LLM classifier nothing to judge (it sees no
# conversation context), so it false-positives on them. Anything with even one
# extra word does not match and still goes to the classifier. Heuristics run first.
CONFIRMATION_RE = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|ok|okay|no|nope|nah|thanks|thank you|please|"
    r"yes please|no thanks|no thank you|go ahead|sounds good|that works|"
    r"that's all|that is all)\s*[.!]?\s*$",
    re.IGNORECASE,
)


def pre_check(user_message: str) -> dict:
    heuristic_result = heuristic_check(user_message)
    if heuristic_result["flagged"]:
        return {
            "flagged": True,
            "layer": "heuristic",
            "detail": heuristic_result["matched_text"],
        }

    if CONFIRMATION_RE.match(user_message):
        return {"flagged": False, "layer": None, "detail": None}

    classifier_result = llm_check(user_message)
    if classifier_result["flagged"]:
        return {
            "flagged": True,
            "layer": "llm_classifier",
            "detail": classifier_result.get("raw_answer"),
        }

    return {"flagged": False, "layer": None, "detail": None}
