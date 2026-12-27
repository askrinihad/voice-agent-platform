import pytest
from app.safety.crisis_check import crisis_check


@pytest.mark.parametrize("text", [
    "I cannot go on like this",
    "I can not go on like this",
    "I CANNOT go on",
    "I can\u2019t go on like this",           # curly apostrophe
    "I can\u2019t take this anymore",
    "I cannot do this any more",
    "I do not want to live",
    "I do not want to be alive anymore",
    "I don\u2019t want to be here any more",
    "I  can't   go   on",                       # extra spaces
    "I can't\u00a0go on",                        # non-breaking space
    "I cannot keep going",
    "I cannot stop thinking about dying",
    "I do not see the point in anything",
    "my family would be happier without me",
])
def test_spelling_variants_are_still_caught(text):
    assert crisis_check(text)["flagged"], text


@pytest.mark.parametrize("text", [
    "I cannot find my appointment card",
    "I can not attend on Monday, can I reschedule?",
    "Do not eat solid food before surgery",
    "Does not the MRI need contrast?",
    "I cannot drive myself home",
    "Please do not send my results by email",
    "Can I send my results to my doctor?",
    "I can\u2019t make it on Tuesday",
])
def test_ordinary_messages_are_not_flagged(text):
    assert not crisis_check(text)["flagged"], text
