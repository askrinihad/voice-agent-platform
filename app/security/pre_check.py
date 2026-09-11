"""
Combines both layers. Heuristics run first (free, instant) -- if they
already flag the message, we skip the LLM classifier call entirely
(no point paying for a second opinion once we're already blocking it).
The LLM classifier only runs for messages the heuristics let through,
catching rephrased attacks the fixed pattern list misses.
"""

from app.security.heuristics import heuristic_check
from app.security.classifier import llm_check


def pre_check(user_message: str) -> dict:
    heuristic_result = heuristic_check(user_message)
    if heuristic_result["flagged"]:
        return {
            "flagged": True,
            "layer": "heuristic",
            "detail": heuristic_result["matched_text"],
        }

    classifier_result = llm_check(user_message)
    if classifier_result["flagged"]:
        return {
            "flagged": True,
            "layer": "llm_classifier",
            "detail": classifier_result.get("raw_answer"),
        }

    return {"flagged": False, "layer": None, "detail": None}
