"""
Unit tests for the agent's routing rules in app/agent/llm.py. No model, no network.

Covers the "which procedure is this for?" rule: it must fire on a vague preparation question
and stay out of the way everywhere else (named procedure, booking, thanks, small talk), ask
at most once, and skip the model call entirely when it fires.
Run: python -m pytest tests/unit -v
"""

import pytest

from app.agent import llm
from app.agent.llm import CLARIFY_PROCEDURE_TEXT, needs_procedure_clarification


def U(text):
    return {"role": "user", "content": text}


def A(text):
    return {"role": "assistant", "content": text, "tool_call": None}


def state(*messages, tool_call_count=0):
    return {"messages": list(messages), "tool_call_count": tool_call_count, "domain": "medical_prep"}


# (id, messages, should the rule fire?)
CASES = [
    ("vague scan", [U("What should I do before my scan?")], True),
    ("scan without contrast", [U("What should I do before scan without contrast?")], True),
    ("how to prepare", [U("How should I prepare?")], True),
    ("what can I eat", [U("What can I eat tomorrow?")], True),
    ("colonoscopy named", [U("What should I do before a colonoscopy?")], False),
    ("mri named", [U("Can I eat before my MRI?")], False),
    ("blood test named", [U("Do I fast before a blood test?")], False),
    ("hello", [U("Hello")], False),
    ("thanks", [U("Thank you so much")], False),
    ("in a hurry", [U("I'm busy and in a hurry")], False),
    ("booking", [U("I want to book an appointment")], False),
    ("opening hours", [U("What are your opening hours?")], False),
    ("answer to the question", [U("What should I do before my scan?"), A(CLARIFY_PROCEDURE_TEXT), U("MRI")], False),
    ("procedure named earlier", [U("Tell me about my colonoscopy"), A("ok"), U("What can I eat before?")], False),
    ("asked once already", [U("How should I prepare?"), A(CLARIFY_PROCEDURE_TEXT),
                            U("I don't know, what should I do before")], False),
    ("last message is not the user's", [U("How should I prepare?"), A("x")], False),
    ("'breakfast' is not 'fast'", [U("I had breakfast")], False),
]


@pytest.mark.parametrize("name,messages,expected", CASES, ids=[c[0] for c in CASES])
def test_clarification_rule(name, messages, expected):
    assert needs_procedure_clarification(state(*messages)) is expected


def test_rule_is_off_inside_a_tool_loop():
    assert needs_procedure_clarification(state(U("How should I prepare?"), tool_call_count=1)) is False


@pytest.mark.parametrize("provider", ["local", "anthropic"])
def test_decide_asks_without_calling_the_model(monkeypatch, provider):
    monkeypatch.setenv("LLM_PROVIDER", provider)

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("the model must not be called for a clarification")

    monkeypatch.setattr(llm, "call_llm_local", must_not_be_called)
    monkeypatch.setattr(llm, "call_llm", must_not_be_called)
    reply = llm.decide(state(U("How should I prepare?")))
    assert reply["role"] == "assistant"
    assert reply["content"] == CLARIFY_PROCEDURE_TEXT
    assert reply["tool_call"] is None


def test_decide_still_uses_the_model_when_a_procedure_is_named(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.delenv("VOICE_MODE", raising=False)  # no knowledge-base prefetch in this test
    calls = []
    monkeypatch.setattr(llm, "call_llm_local", lambda s: calls.append(s) or {"raw": 1})
    monkeypatch.setattr(llm, "parse_openai_response",
                        lambda r: {"role": "assistant", "content": "MODEL ANSWER", "tool_call": None})
    reply = llm.decide(state(U("What should I do before a colonoscopy?")))
    assert calls, "the model should have been called"
    assert reply["content"] == "MODEL ANSWER"
