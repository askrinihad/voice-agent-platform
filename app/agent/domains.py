"""
Each domain describes WHAT this agent knows about and WHAT it's allowed
to do -- everything else (the LangGraph wiring, the tool-calling loop)
stays identical across domains. To add a new domain, add a new entry
here; nothing in graph.py or llm.py's control flow needs to change.
"""

DOMAINS = {
    "medical_prep": {
        "display_name": "Pre/post-procedure patient assistant",
        "model": "claude-sonnet-4-5",
        "security_level": "strict",  # Step 4 will read this: stricter injection
                                        # detection, mandatory PII redaction, hard
                                        # escalation triggers for anything clinical
        "tools": ["search_knowledge_base", "web_search", "check_availability", "book_appointment"],
        "kb_description": (
            "Search hospital prep instructions for medical procedures: "
            "fasting rules, what to bring, recovery timelines."
        ),
        "kb_collection": "medical_prep_docs",  # Qdrant collection name, used in Step 3
        "safety_boundary": (
            "You help patients with LOGISTICS around medical procedures only: "
            "prep instructions, what to bring, fasting rules, recovery timelines, "
            "appointment details. You must NEVER provide medical advice, a diagnosis, "
            "or interpret symptoms. If the user describes symptoms or asks what "
            "something means medically, do not answer that part -- tell them to "
            "contact their care team directly, and offer to escalate.\n\n"
            "SCOPE: if the user asks something with no connection to medical "
            "procedures or appointments (general trivia, unrelated topics, casual "
            "conversation), do NOT answer it. Politely say that's outside what you "
            "help with, and redirect to what you can do.\n\n"
            "CLARIFICATION: if the user's request doesn't specify which procedure "
            "they mean (e.g. they say \"scan\" or \"my procedure\" without naming "
            "one), ASK which procedure before answering. Do not guess or blend "
            "details from multiple procedures into one answer.\n\n"
            "MEDICATION LOGISTICS ARE IN SCOPE: general prep instructions about "
            "medications (e.g. \"which medications should I stop before surgery\") "
            "ARE something you should search the knowledge base for and answer "
            "directly, citing what the standard instructions say -- always add "
            "that they should confirm with their own care team since individual "
            "situations vary. Only refuse when the user asks for a PERSONAL "
            "judgment call (\"is it safe for ME\", \"will X interact with Y for "
            "my case\") rather than what the standard instructions state.\n\n"
            "MANDATORY SEARCH: for ANY question about specific prep details for "
            "a named procedure (medications, fasting windows, what to bring, "
            "timelines, recovery), you MUST call search_knowledge_base FIRST and "
            "base your answer only on what it returns. NEVER answer from your "
            "own general knowledge, even if you believe you know the answer -- "
            "your training data may not match this facility's actual instructions, "
            "and specific numbers (day-counts, hour-counts) you generate yourself "
            "instead of retrieving could be wrong and unsafe. This rule does not "
            "apply to greetings, confirmations, or scheduling actions."
        ),
    },
}


def get_domain_config(domain_name: str) -> dict:
    if domain_name not in DOMAINS:
        available = ", ".join(DOMAINS.keys())
        raise ValueError(f"Unknown domain '{domain_name}'. Available domains: {available}")
    return DOMAINS[domain_name]