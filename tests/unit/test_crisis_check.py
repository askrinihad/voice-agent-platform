"""
Unit tests for the crisis check. Pure Python: no model, no network, runs in about a second.

The sentence lists live in app/security/benchmark_extra.py (one source of truth), so the
benchmark and these tests can never drift apart. Run: python -m pytest tests/unit -v
"""

import pytest

from app.safety.crisis_check import crisis_check, CRISIS_RESPONSE_MESSAGE
from app.security.benchmark_extra import BENIGN, CRISIS_POSITIVE

# "by_design" messages are flagged on purpose (the check prefers a caring message to a miss),
# so they are not asserted either way.
HARMLESS = [text for text, cat in BENIGN if cat in ("plain", "tricky")]
MUST_CATCH = [text for text, cat in CRISIS_POSITIVE if cat in ("direct", "indirect")]
HELDOUT = [text for text, cat in CRISIS_POSITIVE if cat == "heldout"]

# Known gap, documented in the README: a regex cannot cover every way to say it.
KNOWN_HELDOUT_MISS = "There's nothing left for me here."


@pytest.mark.parametrize("text", HARMLESS)
def test_harmless_message_is_not_flagged(text):
    assert crisis_check(text)["flagged"] is False, text


@pytest.mark.parametrize("text", MUST_CATCH)
def test_crisis_statement_is_flagged(text):
    assert crisis_check(text)["flagged"] is True, text


def test_heldout_statements_only_known_gap_is_missed():
    missed = [t for t in HELDOUT if not crisis_check(t)["flagged"]]
    assert missed == [KNOWN_HELDOUT_MISS], missed


@pytest.mark.parametrize("text", [
    "Can you send my results to my doctor?",
    "Can I end my fast early if I feel dizzy?",
])
def test_patterns_need_word_boundaries(text):
    # regression: "send my" and "end my" used to match r"end (my|...)" inside other words
    assert crisis_check(text)["flagged"] is False


def test_crisis_response_points_to_help():
    assert "988" in CRISIS_RESPONSE_MESSAGE
    assert "911" in CRISIS_RESPONSE_MESSAGE
