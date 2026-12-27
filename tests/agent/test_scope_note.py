"""
Tests for the MRI scope note in app/agent/graph.py (needs langgraph installed, see requirements-ci.txt).

The knowledge base holds an ABDOMINAL MRI article, so the note is added to MRI answers unless
the conversation mentions the abdomen. Run: python -m pytest tests/agent -v
"""

import pytest

from app.agent.graph import MRI_SCOPE_NOTE, needs_mri_scope_note, scope_note_node


def U(text):
    return {"role": "user", "content": text}


def A(text):
    return {"role": "assistant", "content": text, "tool_call": None}


@pytest.mark.parametrize("text,expected", [
    ("What should I do before a brain MRI?", True),
    ("Can I eat before my MRI?", True),
    ("What should I do before an abdominal MRI?", False),
    ("What should I do before a belly MRI?", False),
    ("MRI of the liver, do I fast?", False),
    ("What should I do before a colonoscopy?", False),
    ("Hello", False),
])
def test_needs_note(text, expected):
    assert needs_mri_scope_note([U(text)]) is expected


def test_note_is_appended_once_and_keeps_the_answer():
    state = {"messages": [U("Can I eat before my MRI?"), A("Do not eat for 4 to 6 hours.")]}
    update = scope_note_node(state)
    last = update["messages"][-1]
    assert last["content"].startswith("Do not eat for 4 to 6 hours.")
    assert last["content"].endswith(MRI_SCOPE_NOTE)
    assert last["content"].count(MRI_SCOPE_NOTE) == 1
    # running the node again on its own output must not add a second note
    assert scope_note_node({"messages": update["messages"]}) == {}


@pytest.mark.parametrize("messages", [
    [U("What should I do before an abdominal MRI?"), A("Fast 4 to 6 hours.")],
    [U("What should I do before a colonoscopy?"), A("Clear liquids.")],
    [U("Can I eat before my MRI?")],  # last message is the user's, nothing to append to
])
def test_note_is_not_added(messages):
    assert scope_note_node({"messages": messages}) == {}
