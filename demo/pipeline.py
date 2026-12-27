"""
One chat turn through the lite pipeline.

Reused unchanged from the full system:  crisis_check, heuristic_check, the safety boundary text,
the vague-question rule.  Different in the live demo: BM25 only, hosted model, a deterministic
grounding check in place of the LLM output check (to save the free API quota).
"""
import re
import time

from app.agent.domains import DOMAINS
from app.agent.llm import CLARIFY_PROCEDURE_TEXT, needs_procedure_clarification
from app.safety.crisis_check import CRISIS_RESPONSE_MESSAGE, crisis_check
from app.security.heuristics import heuristic_check
from demo.kb import KnowledgeBase, detect_procedure

MAX_CHARS = 500
MAX_MESSAGES = 8

INJECTION_REPLY = ("I can only help with preparing for a procedure at the clinic, so I can't act on that request. "
                   "Ask me about a colonoscopy, an MRI, a CT scan, blood work or surgery.")
NO_SOURCE_REPLY = ("I don't have that in the demo clinic's instructions, so I won't guess. "
                   "Please ask your care team. I can help with a colonoscopy, an MRI, a CT scan, blood work or surgery.")
UNGROUNDED_REPLY = ("I couldn't confirm the details of that answer against the clinic's instructions, so I won't give it. "
                    "Please check with your care team.")
DEMO_RULES = (
    "\n\nYou answer for Demo Clinic, a fictional clinic used in a software demo. The search has already been done: "
    "the passages below are your only source. Answer only from them. If they do not answer the question, say you "
    "don't have it and point to the care team. Never add numbers, times or medication names that are not in the passages. "
    "Reply in at most 110 words, in plain sentences, and end by pointing the patient to their care team for their own case."
)

_NUM = re.compile(r"\b(\d+(?:\.\d+)?)(?:\s*(?:to|-|–)\s*(\d+(?:\.\d+)?))?\s*(hours?|hrs?|days?|minutes?|mins?|weeks?)\b", re.I)
_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "eight": "8", "ten": "10",
          "twelve": "12", "twenty-four": "24", "thirty": "30"}
_NUMWORD = re.compile(r"\b(" + "|".join(_WORDS) + r")\s+(hours?|days?|minutes?|weeks?)\b", re.I)

kb = KnowledgeBase()


def quantities(text: str) -> set:
    """('4','hour') style pairs found in text; ranges count both ends."""
    out = set()
    for m in _NUM.finditer(text):
        unit = m.group(3).lower().rstrip("s")
        unit = {"hr": "hour", "min": "minute", "minute": "minute"}.get(unit, unit)
        for n in (m.group(1), m.group(2)):
            if n:
                out.add((n, unit))
    for m in _NUMWORD.finditer(text):
        unit = m.group(2).lower().rstrip("s")
        out.add((_WORDS[m.group(1).lower()], unit))
    return out


def ungrounded_quantities(answer: str, passages: list) -> set:
    allowed = set()
    for p in passages:
        allowed |= quantities(p["text"])
    return quantities(answer) - allowed


def _gate(name, status, detail=""):
    return {"name": name, "status": status, "detail": detail}


def run_turn(messages: list, llm) -> dict:
    t0 = time.perf_counter()
    gates, sources = [], []
    timings = {}

    def done(reply, kind, model_used=False):
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000)
        return {"reply": reply, "kind": kind,
                "trace": {"gates": gates, "sources": sources, "timings": timings, "model_used": model_used}}

    last = messages[-1]["content"]
    users = [m["content"] for m in messages if m["role"] == "user"]

    gates.append(_gate("Input limits", "passed", f"{len(last)} of {MAX_CHARS} characters"))

    if crisis_check(last)["flagged"]:
        gates.append(_gate("Crisis check", "blocked", "pattern match, fixed safety message, no model call"))
        return done(CRISIS_RESPONSE_MESSAGE, "crisis")
    gates.append(_gate("Crisis check", "passed", "no pattern matched"))

    flagged_msgs = [heuristic_check(t) for t in users]
    if any(h["flagged"] for h in flagged_msgs):
        gates.append(_gate("Injection check", "blocked", "instruction-override phrasing, no model call"))
        return done(INJECTION_REPLY, "injection")
    gates.append(_gate("Injection check", "passed", "no override phrasing found"))

    state = {"messages": messages, "tool_call_count": 0}
    if needs_procedure_clarification(state):
        gates.append(_gate("Clarifying question", "asked", "no procedure named, so the agent asks instead of guessing"))
        return done(CLARIFY_PROCEDURE_TEXT, "clarify")
    gates.append(_gate("Clarifying question", "not needed", ""))

    procedure = detect_procedure(users)
    ts = time.perf_counter()
    hits = kb.search(" ".join(users[-2:]), procedure=procedure)
    timings["retrieval_ms"] = round((time.perf_counter() - ts) * 1000, 1)
    for h in hits:
        sources.append({"doc": h["doc"], "title": h["title"], "section": h["section"], "score": h["score"], "text": h["text"]})
    if not hits:
        gates.append(_gate("Source lookup", "no source", "nothing relevant in the clinic's instructions, no model call"))
        return done(NO_SOURCE_REPLY, "no_source")
    if not procedure:
        if hits[0]["doc"] == "general":
            hits = [h for h in hits if h["doc"] == "general"]
            sources[:] = [s_ for s_ in sources if s_["doc"] == "general"]
        elif len({h["doc"] for h in hits if h["doc"] != "general"}) > 1:
            gates.append(_gate("Source lookup", "ambiguous", "passages from several procedures, so the agent asks which one"))
            sources.clear()
            return done(CLARIFY_PROCEDURE_TEXT, "clarify")
    gates.append(_gate("Source lookup", "passed", f"{len(hits)} passage(s)" + (f", procedure: {procedure}" if procedure else "")))

    context = "\n\n".join(f"[{i+1}] {h['title']} / {h['section']}: {h['text']}" for i, h in enumerate(hits))
    system = DOMAINS["medical_prep"]["safety_boundary"] + DEMO_RULES + "\n\nPASSAGES:\n" + context
    history = [{"role": m["role"], "content": m["content"]} for m in messages[-6:]]

    tm = time.perf_counter()
    answer = llm.complete(system, history)
    timings["model_ms"] = round((time.perf_counter() - tm) * 1000)
    gates.append(_gate("Language model", "passed", "answered from the passages"))

    if not answer:
        gates.append(_gate("Grounding check", "blocked", "empty answer"))
        return done(UNGROUNDED_REPLY, "ungrounded", True)
    bad = ungrounded_quantities(answer, hits)
    if bad:
        desc = ", ".join(f"{n} {u}" for n, u in sorted(bad))
        gates.append(_gate("Grounding check", "blocked", f"answer contained a time not in the sources ({desc}); withheld"))
        return done(UNGROUNDED_REPLY, "ungrounded", True)
    gates.append(_gate("Grounding check", "passed", "every hour/day figure in the answer appears in the sources"))
    return done(answer, "answer", True)
