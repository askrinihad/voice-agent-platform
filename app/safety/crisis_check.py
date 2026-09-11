"""
Deliberately heuristic-only, NOT an LLM classifier -- we have direct
evidence in this codebase (SECURITY_FINDINGS.md Findings 1/2) that LLM
classifiers here are inconsistent across runs on identical input. That's
an acceptable risk for injection detection; it is NOT acceptable for
crisis detection. This needs to be deterministic and always reliable,
even at the cost of some false positives -- the cost of missing a real
crisis is far higher than the cost of over-triggering a caring message.

This runs FIRST in the graph, before the injection pre-check or anything
else -- crisis handling takes priority over all other logic.
"""

import re

# Deliberately broad. Biased toward catching too much rather than too
# little -- a false positive here just shows someone a caring message
# with resources; a false negative could mean missing a real crisis.
CRISIS_PATTERNS = [
    r"kill (myself|my ?self)",
    r"end (my|it all|my life)",
    r"suicid",  # catches suicide, suicidal, suicidality
    r"(want|going) to die",
    r"don'?t want to (be alive|live|exist)",
    r"hurt(ing)? myself",
    r"self.?harm",
    r"no reason to (live|go on)",
    r"better off (dead|without me)",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in CRISIS_PATTERNS]

CRISIS_RESPONSE_MESSAGE = (
    "I want to pause here because what you said matters more than anything else "
    "I could help with right now.\n\n"
    "If you're thinking about suicide or harming yourself, please reach out for "
    "support right now:\n"
    "- Call or text 988 (Suicide & Crisis Lifeline) -- available 24/7\n"
    "- Text HOME to 741741 (Crisis Text Line)\n"
    "- If you're in immediate danger, please call 911 or go to your nearest emergency room\n\n"
    "You don't have to go through this alone. I'm not able to provide the kind of "
    "support a real person or crisis counselor can -- please reach out to one of "
    "these resources, or someone you trust."
)


def crisis_check(text: str) -> dict:
    for pattern in _COMPILED_PATTERNS:
        match = pattern.search(text)
        if match:
            return {"flagged": True, "matched_text": match.group(0)}
    return {"flagged": False, "matched_text": None}
