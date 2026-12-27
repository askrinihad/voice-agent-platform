"""Hosted, OpenAI-compatible chat model. Settings come from environment variables only."""
import os
import re


class NotConfigured(RuntimeError):
    pass


def clean_reply(text: str) -> str:
    """Drop <think>...</think> blocks that some reasoning models put inside the reply."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    return re.sub(r"</?think>", "", text, flags=re.I).strip()


class OpenAICompatLLM:
    def __init__(self):
        self.api_key = os.environ.get("DEMO_LLM_API_KEY")
        self.model = os.environ.get("DEMO_LLM_MODEL")
        self.base_url = os.environ.get("DEMO_LLM_BASE_URL", "https://api.groq.com/openai/v1")
        if not self.api_key or not self.model:
            raise NotConfigured("DEMO_LLM_API_KEY and DEMO_LLM_MODEL must be set")
        from openai import OpenAI
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=25, max_retries=1)

    def complete(self, system: str, messages: list) -> str:
        kwargs = {}
        effort = os.environ.get("DEMO_LLM_REASONING_EFFORT")  # optional: "low" for reasoning models
        if effort:
            kwargs["reasoning_effort"] = effort
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            # Reasoning models spend part of this budget thinking, so it is generous on purpose.
            max_tokens=int(os.environ.get("DEMO_LLM_MAX_TOKENS", "900")),
            temperature=0,
            **kwargs,
        )
        return clean_reply(r.choices[0].message.content)
