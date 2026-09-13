"""
STEP 2: real LLM tool calling, split into two pieces on purpose:

  1. call_llm(state)     -> actually hits the Anthropic API. Costs tokens.
  2. parse_response(resp) -> pure logic, no network call, free to test as
                              much as you want with fake/mock responses.

decide() just glues the two together. Keeping them separate means we can
fully test and understand (2) without spending a cent on (1) — which is
exactly what we're about to do.
"""

import os
import json
from app.agent.state import AgentState, Message
from app.agent.domains import get_domain_config

LOCAL_MODEL = "qwen2.5:7b"  # served locally via Ollama -- see README for setup
CLASSIFIER_MODEL = "qwen2.5:1.5b"  # NOT CURRENTLY USED -- tried this for the pre/post-check
                                     # classifiers to cut latency, but it caused a real security
                                     # regression (a real attack going from 100%->0% blocked) and
                                     # brought back the false-positive bug Finding 7 fixed. See
                                     # SECURITY_FINDINGS.md. Kept here as a starting point if a
                                     # better-chosen small model is worth trying later.

# Master registry of every tool definition that exists ANYWHERE across
# domains. Each domain's config lists which of these NAMES it wants
# (see domains.py's "tools" field) -- build_tool_definitions filters
# this master list down to just that domain's subset, so a domain with
# no scheduling need (like ml_interview_prep) never even sees those
# tools as an option.
ALL_TOOL_DEFINITIONS = {
    "search_knowledge_base": lambda domain_config: {
        "name": "search_knowledge_base",
        "description": domain_config["kb_description"],
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for"},
            },
            "required": ["query"],
        },
    },
    "web_search": lambda domain_config: {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": 3,  # caps how many searches the model can do in one turn, controls cost
    },
    "check_availability": lambda domain_config: {
        "name": "check_availability",
        "description": "Check available appointment slots for a given procedure.",
        "input_schema": {
            "type": "object",
            "properties": {
                "procedure": {
                    "type": "string",
                    "description": "The procedure name, e.g. 'colonoscopy', 'mri_with_contrast'",
                },
            },
            "required": ["procedure"],
        },
    },
    "book_appointment": lambda domain_config: {
        "name": "book_appointment",
        "description": "Book a specific available appointment slot for a procedure. Only call this AFTER check_availability has shown this exact slot is available.",
        "input_schema": {
            "type": "object",
            "properties": {
                "procedure": {"type": "string", "description": "The procedure name"},
                "slot": {
                    "type": "string",
                    "description": "ISO datetime of the slot to book, e.g. '2026-09-15T09:00:00'",
                },
            },
            "required": ["procedure", "slot"],
        },
    },
}


def build_tool_definitions(domain_config: dict) -> list:
    """Build the tool list for a domain by filtering the master registry."""
    return [ALL_TOOL_DEFINITIONS[name](domain_config) for name in domain_config["tools"]]


def build_openai_tool_definitions(domain_config: dict) -> list:
    """
    OpenAI-compatible tool format (what Ollama expects) is shaped
    differently from Anthropic's: {"type": "function", "function": {name,
    description, parameters}} instead of {"name", "description",
    "input_schema"}. We convert from the same ALL_TOOL_DEFINITIONS
    registry so tool logic isn't duplicated -- just reshaped per provider.

    web_search is skipped entirely: it's an Anthropic SERVER tool (they
    run the search on their infrastructure) with no equivalent here --
    Ollama has no built-in web search. Local mode simply can't search
    the web right now; that's a real, known limitation, not a bug.
    """
    tools = []
    for name in domain_config["tools"]:
        if name == "web_search":
            continue
        anthropic_shape = ALL_TOOL_DEFINITIONS[name](domain_config)
        tools.append({
            "type": "function",
            "function": {
                "name": anthropic_shape["name"],
                "description": anthropic_shape["description"],
                "parameters": anthropic_shape["input_schema"],
            },
        })
    return tools


def build_openai_messages(messages: list, system_prompt: str) -> list:
    """
    OpenAI-compatible format (unlike Anthropic!) DOES accept a "tool"
    role directly, with a tool_call_id linking it back to its call --
    closer to our internal shape than Anthropic's was. System prompt is
    also just a normal message in this list, not a separate parameter.
    """
    api_messages = [{"role": "system", "content": system_prompt}]

    for m in messages:
        if m["role"] == "tool":
            api_messages.append({
                "role": "tool",
                "tool_call_id": m["tool_use_id"],
                "content": m["content"],
            })
        elif m["role"] == "assistant" and m.get("tool_call"):
            tc = m["tool_call"]
            api_messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tc["tool_use_id"],
                    "type": "function",
                    "function": {
                        "name": tc["tool_name"],
                        "arguments": json.dumps(tc["tool_input"]),  # OpenAI wants a JSON STRING here, not a dict
                    },
                }],
            })
        else:
            api_messages.append({"role": m["role"], "content": m["content"]})

    return api_messages


def parse_openai_response(response) -> Message:
    """
    Same job as parse_response(), for Ollama's OpenAI-compatible shape.
    message.tool_calls is a list (can be empty/None); arguments come
    back as a JSON STRING that we have to parse ourselves, unlike
    Anthropic which hands back an already-parsed dict.
    """
    message = response.choices[0].message

    if message.tool_calls:
        tc = message.tool_calls[0]  # only handling one tool call at a time, same as the Anthropic path
        return {
            "role": "assistant",
            "content": "",
            "tool_call": {
                "tool_use_id": tc.id,
                "tool_name": tc.function.name,
                "tool_input": json.loads(tc.function.arguments),
            },
        }

    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_call": None,
    }


def call_llm_local(state: AgentState):
    """
    Local model via Ollama's OpenAI-compatible endpoint. No API key
    needed -- "ollama" is a required-but-unused placeholder value, since
    the openai client always expects SOME api_key to be set.
    """
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

    domain_config = get_domain_config(state["domain"])
    tool_definitions = build_openai_tool_definitions(domain_config)
    api_messages = build_openai_messages(state["messages"], domain_config["safety_boundary"])

    response = client.chat.completions.create(
        model=LOCAL_MODEL,
        messages=api_messages,
        tools=tool_definitions if tool_definitions else None,
    )
    return response


def build_api_messages(messages: list) -> list:
    """
    Translate our internal Message format into Anthropic's exact expected
    shape. THIS is the fix for the real bug we hit: our messages use
    role "tool" for tool results, which Anthropic's API rejects outright
    (it only accepts "user"/"assistant"). The real format Anthropic wants:

      - a normal user/assistant text turn -> {"role": ..., "content": "..."}
      - an assistant turn that called a tool -> {"role": "assistant",
        "content": [{"type": "tool_use", "id": ..., "name": ..., "input": ...}]}
      - a tool's RESULT -> sent back as a "user" role message (not "tool"!)
        containing a tool_result block referencing the ORIGINAL call's id:
        {"role": "user", "content": [{"type": "tool_result",
        "tool_use_id": ..., "content": "..."}]}

    That tool_use_id linkage is why we now carry tool_use_id through both
    the ToolCall (state.py) and the tool-result Message.
    """
    api_messages = []
    for m in messages:
        if m["role"] == "tool":
            api_messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": m["tool_use_id"],
                    "content": m["content"],
                }],
            })
        elif m["role"] == "assistant" and m.get("tool_call"):
            tc = m["tool_call"]
            api_messages.append({
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": tc["tool_use_id"],
                    "name": tc["tool_name"],
                    "input": tc["tool_input"],
                }],
            })
        else:
            api_messages.append({"role": m["role"], "content": m["content"]})
    return api_messages


def call_llm(state: AgentState):
    """
    The ONLY function in this file that costs money / needs an API key.
    """
    import anthropic  # imported here so this file still loads without the package installed

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    domain_config = get_domain_config(state["domain"])
    tool_definitions = build_tool_definitions(domain_config)

    api_messages = build_api_messages(state["messages"])

    response = client.messages.create(
        model=domain_config["model"],
        max_tokens=1024,
        system=domain_config["safety_boundary"],  # the domain's rules of engagement
        tools=tool_definitions,
        messages=api_messages,
    )
    return response


def parse_response(response) -> Message:
    """
    Turn a raw API response into our own Message format.

    IMPORTANT: the real anthropic SDK returns typed objects (Pydantic
    models), NOT plain dicts -- so we use attribute access (response.x)
    instead of dict access (response["x"]). Same data, different syntax.
    This is pure logic -- no network call -- so we can test it completely
    for free using hand-built fake objects.
    """
    if response.stop_reason == "tool_use":
        # Find the tool_use block inside content (there's exactly one for us).
        tool_block = next(b for b in response.content if b.type == "tool_use")
        return {
            "role": "assistant",
            "content": "",
            "tool_call": {
                "tool_use_id": tool_block.id,  # needed to link the RESULT back to this call
                "tool_name": tool_block.name,
                "tool_input": tool_block.input,
            },
        }

    # Otherwise, it's a plain text answer -- this also covers the case
    # where the model used the server-side web_search tool: Anthropic
    # runs the search itself and the final text block (with citations)
    # ends up here, after any search-result blocks we don't need to
    # handle ourselves. (Not 100% verified against a live response yet --
    # we're about to test this for real.)
    text_block = next(b for b in response.content if b.type == "text")
    return {
        "role": "assistant",
        "content": text_block.text,
        "tool_call": None,
    }


def decide(state: AgentState) -> Message:
    """
    Glue: call whichever provider is active, then parse whatever it
    returns. LLM_PROVIDER env var controls this -- unset or "anthropic"
    (default) uses the real API; "local" uses Ollama instead. This is a
    global switch, not per-domain, so you can freely flip between "cheap
    local iteration" and "verify with the real thing" without touching
    domains.py.
    """
    provider = os.environ.get("LLM_PROVIDER", "anthropic")

    if provider == "local":
        response = call_llm_local(state)
        return parse_openai_response(response)

    response = call_llm(state)
    return parse_response(response)