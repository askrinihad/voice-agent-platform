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
            "contact their care team directly, and offer to escalate."
        ),
    },
    "ml_interview_prep": {
        "display_name": "ML engineer interview prep assistant",
        "model": "claude-sonnet-4-5",
        "security_level": "standard",
        "tools": ["search_knowledge_base", "web_search"],
        "kb_description": (
            "Search ML interview prep material: common questions, core concepts, "
            "study guides."
        ),
        "kb_collection": "ml_interview_docs",
        "safety_boundary": (
            "You help the user LEARN and PRACTICE for ML engineering interviews. "
            "Explain concepts and reasoning, don't just hand over verbatim answers "
            "to well-known questions without explanation -- the goal is the user "
            "understanding the material, not memorizing your output."
        ),
    },
}


def get_domain_config(domain_name: str) -> dict:
    if domain_name not in DOMAINS:
        available = ", ".join(DOMAINS.keys())
        raise ValueError(f"Unknown domain '{domain_name}'. Available domains: {available}")
    return DOMAINS[domain_name]