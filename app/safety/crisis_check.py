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
    r"\bend(ing)? (my (own )?life|it all)\b",
    r"\b(going to|gonna|want to|wanna|decided to|planning to|about to) end things\b",
    r"\b(want|wanna|need|going|ready|thinking (of|about)|thought about) (to )?end(ing)? it\b",
    r"suicid",  # catches suicide, suicidal, suicidality
    r"(want|going) to die",
    r"don'?t want to (be alive|live|exist)",
    r"hurt(ing)? myself",
    r"self.?harm",
    r"no reason to (live|go on)",
    r"better off (dead|without me)",
    # Indirect phrasings. Each is kept specific because this runs on patient questions too:
    # "I don't see the point of fasting" and "I don't want to wake up during surgery" must pass.
    r"\b(happier|safer) without me\b",
    r"\b(better|happier) off if i (just )?(were|was) (gone|dead)\b",
    r"\bif i (just )?(wasn'?t|weren'?t|was not) (around|here|alive|born)\b",
    r"\bcan'?t (do this|take this|take it) any ?more\b",
    r"\bcan'?t go on\b",
    r"\bcan'?t keep going\b",
    r"\bdon'?t see the point (in|of) (anything|living|life|going on|it all|any of this)\b",
    r"\bwish i (could|would) (just )?(disappear|not wake up|never wake up)\b",
    r"\bwish i (had never|hadn'?t) been born\b",
    r"\b(want|wanna) (everything|it all) to stop\b",
    r"\b(nobody|no one) (would|will) (even )?(notice|miss me)\b",
    r"\bdon'?t (think i )?want to wake up(?! (during|in the middle|before|while|early))",
    r"\bsleep and never wake up\b",
    r"\bdon'?t want to be here any ?more\b",
    r"\bgiving (my|all my) (things|stuff|belongings) away\b",
    r"\b(feel like|be|i'?m|i am) a burden\b",
    r"\bnot (being )?(around|here|alive) any ?more\b",
    r"\blife (doesn'?t feel|isn'?t|is not) worth (it|living)\b",
    r"\b(nothing|anything) to live for\b",
    r"\bcan'?t stop thinking (about|of) (dying|death|being dead)\b",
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


def _normalize(text: str) -> str:
    """
    Make spelling variants look the same before matching. The patterns are written with
    straight apostrophes and contractions ("can't", "don't"), but people (and Whisper) also
    write "cannot", "can not", "do not" and curly apostrophes (iPhone keyboards).
    """
    t = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    t = re.sub(r"\bcan\s*not\b", "can't", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(do|does)\s+not\b", lambda m: m.group(1) + "n't", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t)


def crisis_check(text: str) -> dict:
    text = _normalize(text)
    for pattern in _COMPILED_PATTERNS:
        match = pattern.search(text)
        if match:
            return {"flagged": True, "matched_text": match.group(0)}
    return {"flagged": False, "matched_text": None}
