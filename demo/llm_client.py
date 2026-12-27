"""Hosted, OpenAI-compatible chat model. Settings come from environment variables only."""
import os


class NotConfigured(RuntimeError):
    pass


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
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            max_tokens=320,
            temperature=0,
        )
        return (r.choices[0].message.content or "").strip()
