"""
Tests for strip_filler in app/voice/livekit_agent.py.

The spoken filler ("One moment.") ends up in the chat history; it must be removed before the
history goes back to the model. A filler cut off by an interruption leaves only its first
words and must be removed too.
"""

import pytest

from app.voice.livekit_agent import FILLERS, strip_filler


@pytest.mark.parametrize("filler", FILLERS)
def test_filler_prefix_is_removed(filler):
    assert strip_filler(f"{filler} For a colonoscopy, follow a clear liquid diet.") == \
        "For a colonoscopy, follow a clear liquid diet."


def test_leading_whitespace_is_ignored():
    assert strip_filler("  \n One moment. The answer.") == "The answer."


def test_filler_alone_becomes_empty():
    assert strip_filler(FILLERS[0]) == ""


@pytest.mark.parametrize("fragment", ["Give", "One", "Let me", "Give me a second"])
def test_cut_off_filler_is_removed(fragment):
    assert strip_filler(fragment) == ""


@pytest.mark.parametrize("text", [
    "For a colonoscopy, follow a clear liquid diet.",
    "One more thing about your MRI.",
    "Gives a clearer picture.",
    "",
])
def test_normal_text_is_untouched(text):
    assert strip_filler(text) == text
