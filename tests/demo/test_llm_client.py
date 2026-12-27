import pytest
from types import SimpleNamespace
from demo.llm_client import NotConfigured, OpenAICompatLLM, clean_reply


class FakeCompletions:
    def __init__(self, content):
        self.content, self.kwargs = content, None

    def create(self, **kw):
        self.kwargs = kw
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def make(monkeypatch, content="Answer.", **env):
    monkeypatch.setenv("DEMO_LLM_API_KEY", "k")
    monkeypatch.setenv("DEMO_LLM_MODEL", "m")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    llm = OpenAICompatLLM()
    fake = FakeCompletions(content)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return llm, fake


def test_requires_key_and_model(monkeypatch):
    monkeypatch.delenv("DEMO_LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEMO_LLM_MODEL", raising=False)
    with pytest.raises(NotConfigured):
        OpenAICompatLLM()


def test_defaults_and_no_reasoning_param(monkeypatch):
    llm, fake = make(monkeypatch)
    assert llm.complete("sys", [{"role": "user", "content": "hi"}]) == "Answer."
    assert fake.kwargs["max_tokens"] == 900 and fake.kwargs["temperature"] == 0
    assert "reasoning_effort" not in fake.kwargs
    assert fake.kwargs["messages"][0] == {"role": "system", "content": "sys"}


def test_optional_reasoning_effort_and_max_tokens(monkeypatch):
    llm, fake = make(monkeypatch, DEMO_LLM_REASONING_EFFORT="low", DEMO_LLM_MAX_TOKENS="500")
    llm.complete("s", [{"role": "user", "content": "hi"}])
    assert fake.kwargs["reasoning_effort"] == "low" and fake.kwargs["max_tokens"] == 500


def test_think_blocks_are_removed(monkeypatch):
    llm, _ = make(monkeypatch, content="<think>step by step\nmore</think>\nFinal answer.")
    assert llm.complete("s", [{"role": "user", "content": "hi"}]) == "Final answer."


@pytest.mark.parametrize("raw,expect", [(None, ""), ("", ""), ("plain", "plain"), ("<think>x</think>ok", "ok"), ("</think>ok", "ok")])
def test_clean_reply(raw, expect):
    assert clean_reply(raw) == expect
