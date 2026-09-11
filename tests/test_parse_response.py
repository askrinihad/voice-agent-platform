"""
Run: python -m tests.test_parse_response

This calls ONLY parse_response() — never call_llm() — so it costs
nothing and needs no API key. It proves our parsing logic is correct
before we ever spend money hitting the real API.

Mocks use SimpleNamespace instead of dicts, because the real anthropic
SDK returns objects with attribute access (response.stop_reason), not
dict access (response["stop_reason"]) -- we hit this exact mismatch as
a real bug once, so the test now matches reality.
"""

from types import SimpleNamespace
from app.agent.llm import parse_response

# Same shape as Anthropic's real API response, but built with
# SimpleNamespace so attribute access (.stop_reason, .content) works,
# matching the real SDK's objects instead of our old dict mocks.
mock_tool_call_response = SimpleNamespace(
    content=[
        SimpleNamespace(
            type="tool_use",
            id="toolu_01xyz789",
            name="search_knowledge_base",
            input={"query": "refund policy"},
        )
    ],
    stop_reason="tool_use",
)

mock_text_response = SimpleNamespace(
    content=[SimpleNamespace(type="text", text="Hi! How can I help you today?")],
    stop_reason="end_turn",
)


def test_tool_call_case():
    result = parse_response(mock_tool_call_response)
    print("Tool-call case ->", result)
    assert result["tool_call"]["tool_name"] == "search_knowledge_base"
    assert result["tool_call"]["tool_input"] == {"query": "refund policy"}  # now the WHOLE args dict
    assert result["tool_call"]["tool_use_id"] == "toolu_01xyz789"  # needed to link the result back later
    assert result["content"] == ""
    print("  PASSED\n")


def test_text_case():
    result = parse_response(mock_text_response)
    print("Plain-text case ->", result)
    assert result["tool_call"] is None
    assert result["content"] == "Hi! How can I help you today?"
    print("  PASSED\n")


if __name__ == "__main__":
    test_tool_call_case()
    test_text_case()
    print("All tests passed — parse_response() logic is correct.")
    print("Nothing above cost a single token; call_llm() was never invoked.")