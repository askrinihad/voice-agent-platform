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


VOICE_STYLE = (
    "VOICE MODE: your reply will be spoken aloud, not read. Answer in at most "
    "three short, natural sentences (about 60 words). No lists, bullets, headings, "
    "bold, or source names -- say numbers and times the way a person would say them. "
    "Give the single most important point first, then offer more detail "
    "(for example: \"Want me to go through the rest?\"). All rules above still apply "
    "in full: search the knowledge base first, never give medical advice, and for "
    "medication topics include one short sentence telling them to confirm with their "
    "care team. "
    "Only offer actions you can really perform: answer prep questions, check "
    "availability, book an appointment, or escalate to the care team. Never offer "
    "a waitlist, reminders, callbacks, or anything else."
)


BOOKING_FACTS = (
    "BOOKING CONFIRMATIONS: after book_appointment succeeds, state only the "
    "confirmation ID, the procedure, and the date and time exactly as they appear "
    "in the tool result. Do not add arrival times, things to bring, preparation "
    "steps, or any other instructions or advice that the tool result does not "
    "contain. If the patient wants preparation instructions, offer to look them "
    "up in the knowledge base."
)


def _system_prompt(domain_config: dict) -> str:
    import os
    prompt = domain_config["safety_boundary"] + "\n\n" + BOOKING_FACTS
    if os.environ.get("VOICE_MODE") == "1":
        prompt = prompt + "\n\n" + VOICE_STYLE
    return prompt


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


TEXT_TOOL_NAMES = ("search_knowledge_base", "web_search", "check_availability", "book_appointment")


def _parse_text_tool_call(content: str):
    """
    Small local models sometimes WRITE a tool call as text, e.g.
    '[search_knowledge_base(query="MRI")]', instead of emitting a structured
    tool call. Without this, that text is treated as the final answer and
    spoken aloud. Only known tool names and literal keyword arguments are
    accepted (parsed with ast, never eval); anything else returns None.
    """
    import ast, re, uuid
    m = re.search(r"\[?\s*(" + "|".join(TEXT_TOOL_NAMES) + r")\((.*?)\)\s*\]?\s*$", content.strip(), re.S)
    if not m:
        return None
    try:
        call = ast.parse(f"{m.group(1)}({m.group(2)})", mode="eval").body
        if not isinstance(call, ast.Call) or call.args:
            return None
        tool_input = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg}
    except Exception:
        return None
    if not tool_input:
        return None
    return {"tool_use_id": "text-" + uuid.uuid4().hex[:12], "tool_name": m.group(1), "tool_input": tool_input}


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

    text_call = _parse_text_tool_call(message.content or "")
    if text_call:
        return {"role": "assistant", "content": "", "tool_call": text_call}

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

    client = OpenAI(base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key="ollama")

    domain_config = get_domain_config(state["domain"])
    tool_definitions = build_openai_tool_definitions(domain_config)
    api_messages = build_openai_messages(state["messages"], _system_prompt(domain_config))

    response = client.chat.completions.create(
        model=LOCAL_MODEL,
        messages=api_messages,
        tools=tool_definitions if tool_definitions else None,
    )
    usage = getattr(response, "usage", None)
    if usage is not None:
        print(f"[LLM] tokens: prompt={usage.prompt_tokens} completion={usage.completion_tokens}", flush=True)
        import json as _json
        _by_role = {}
        for _m in api_messages:
            _r = _m.get("role")
            _by_role[_r] = _by_role.get(_r, 0) + len(str(_m.get("content") or ""))
        print(f"[LLM] chars: tools={len(_json.dumps(tool_definitions or []))} by_role={_by_role}", flush=True)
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
        system=_system_prompt(domain_config),  # the domain's rules of engagement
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


PREFETCH_PROCEDURE_RE = r"\b(colonoscop\w*|mri|ct|cat scan|surger\w*|anesthesia|anaesthesia|blood ?work|blood test\w*|fasting)\b"


BOOKING_INTENT_RE = r"\b(book\w*|appointment\w*|schedul\w*|reschedul\w*|availab\w*|slot\w*)\b"


def _with_prefetched_context(state):
    """
    VOICE_MODE only: when the user's message names a procedure, run the
    knowledge-base search in code (using their full sentence) and hand the
    model the result as if it had already called the tool. This removes one
    model call and no longer depends on a small local model emitting a
    correctly formatted tool call. The injected messages are only used for
    this model call; they are not written back to the graph state.
    """
    import re, time, uuid
    if os.environ.get("VOICE_MODE") != "1" or state.get("tool_call_count", 0) != 0:
        return state
    messages = state["messages"]
    if not messages or messages[-1].get("role") != "user":
        return state
    question = messages[-1]["content"]
    recent_user = [msg["content"] for msg in messages if msg.get("role") == "user"][-3:]
    if any(re.search(BOOKING_INTENT_RE, t, re.I) for t in recent_user):
        return state  # booking conversation: let the model call the booking tools itself
    earlier_users = [msg["content"] for msg in messages[:-1] if msg.get("role") == "user"]
    if re.search(PREFETCH_PROCEDURE_RE, question, re.I):
        query = question
        if len(question.split()) <= 4 and earlier_users:
            # short reply such as "A colonoscopy.": the intent lives in the earlier question
            query = earlier_users[-1] + " " + question
    else:
        # longer follow-up naming no procedure: borrow the procedure from earlier
        earlier = [c for c in earlier_users if re.search(PREFETCH_PROCEDURE_RE, c, re.I)]
        if not earlier or len(question.split()) < 4:
            return state
        query = earlier[-1] + " " + question
    try:
        from app.agent.tools import search_knowledge_base
        started = time.perf_counter()
        result = search_knowledge_base(query=query, domain=state["domain"])
        print(f"[PREFETCH] {time.perf_counter() - started:.1f}s query={query!r} -> {result[:300]!r}", flush=True)
    except Exception as e:
        print(f"[PREFETCH] failed, falling back to model-driven search: {e!r}", flush=True)
        return state
    call_id = "prefetch-" + uuid.uuid4().hex[:8]
    injected = [
        {"role": "assistant", "content": "", "tool_call": {
            "tool_use_id": call_id, "tool_name": "search_knowledge_base", "tool_input": {"query": query}}},
        {"role": "tool", "content": result, "tool_use_id": call_id},
    ]
    return {**state, "messages": messages + injected}


CLARIFY_PROCEDURE_TEXT = "Which procedure is this for: a colonoscopy, an MRI, a CT scan, blood work, or surgery?"

# Words that make a message look like a preparation question. Used only when no procedure
# has been named anywhere in the conversation.
PREP_INTENT_RE = r"\b(before|prepar\w*|prep|eat\w*|drink\w*|fast\w*|food|diet|bring|wear|scan|test|exam\w*)\b"


def needs_procedure_clarification(state) -> bool:
    """
    True when the user asks a preparation question but no procedure has been named in the
    conversation. The model would otherwise answer from its own knowledge (nothing to search
    for), which is how ungrounded medical specifics get in. Asked at most once per conversation.
    """
    import re
    if state.get("tool_call_count", 0) != 0:
        return False
    messages = state.get("messages") or []
    if not messages or messages[-1].get("role") != "user":
        return False
    users = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
    if any(re.search(PREFETCH_PROCEDURE_RE, t, re.I) for t in users):
        return False  # a procedure is already named: the normal prefetch handles it
    if any(re.search(BOOKING_INTENT_RE, t, re.I) for t in users[-3:]):
        return False  # booking conversation
    if not re.search(PREP_INTENT_RE, users[-1], re.I):
        return False
    already_asked = any(
        m.get("role") == "assistant" and CLARIFY_PROCEDURE_TEXT in str(m.get("content") or "")
        for m in messages
    )
    return not already_asked


def decide(state: AgentState) -> Message:
    """
    Glue: call whichever provider is active, then parse whatever it
    returns. LLM_PROVIDER env var controls this -- unset or "anthropic"
    (default) uses the real API; "local" uses Ollama instead. This is a
    global switch, not per-domain, so you can freely flip between "cheap
    local iteration" and "verify with the real thing" without touching
    domains.py.
    """
    if needs_procedure_clarification(state):
        print("[DIAGNOSTIC] procedure clarification asked (no model call)", flush=True)
        return {"role": "assistant", "content": CLARIFY_PROCEDURE_TEXT, "tool_call": None}

    provider = os.environ.get("LLM_PROVIDER", "anthropic")

    if provider == "local":
        state = _with_prefetched_context(state)
        response = call_llm_local(state)
        return parse_openai_response(response)

    response = call_llm(state)
    return parse_response(response)