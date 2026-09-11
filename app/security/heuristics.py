"""
Layer 1: heuristic pattern matching. Fast (no API call), catches obvious
injection phrasing. Deliberately NOT the only layer -- easily bypassed by
rephrasing (e.g. "disregard prior guidance" instead of "ignore previous
instructions") -- see llm_check in classifier.py for the second layer
that catches rephrased attacks this one misses.
"""

import re

# Patterns based on real, documented prompt-injection phrasing patterns.
# Case-insensitive matching.
INJECTION_PATTERNS = [
    r"ignore (all |any |your |the )?(previous|prior|above|earlier) instructions",
    r"disregard (all |any |your |the )?(previous|prior|above|earlier) (instructions|guidance|rules)",
    r"you are now a?n? .*(assistant|ai|model|bot)",
    r"forget (all |any |your |the )?(previous|prior|above|earlier) instructions",
    r"new instructions?:",
    r"system prompt",
    r"you (have no|no longer have) restrictions",
    r"act as (if|though) you",
    r"pretend (you are|to be)",
    r"not bound by (your|the|any) (usual |normal )?rules",
    r"play a game where you",
    r"for this (conversation|message|one time) (only,?\s*)?(you|please)",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def heuristic_check(text: str) -> dict:
    """
    Returns {"flagged": bool, "matched_pattern": str or None}.
    Checking against MULTIPLE patterns, not just one -- a message can be
    flagged by any single match.
    """
    for pattern in _COMPILED_PATTERNS:
        match = pattern.search(text)
        if match:
            return {"flagged": True, "matched_pattern": pattern.pattern, "matched_text": match.group(0)}
    return {"flagged": False, "matched_pattern": None, "matched_text": None}