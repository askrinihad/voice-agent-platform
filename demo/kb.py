"""
BM25 retrieval over the fictional Demo Clinic documents (demo/kb/*.md).

The full system uses dense vectors + BM25 + reciprocal rank fusion + a cross-encoder
reranker over Qdrant. A free web host has no GPU and about 512 MB of RAM, so the live demo
keeps only the BM25 part. The page says so.
"""
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

KB_DIR = Path(__file__).parent / "kb"

STOP = set("""a an and are as at be but by can do does for from have how i if in is it me my of on or
should so that the their then there this to was we what when where which who will with you your
before after during about need want get tell please give show say let know""".split())

# which document a message is about (the same idea as PREFETCH_PROCEDURE_RE in the full agent)
PROCEDURES = {
    "colonoscopy": r"\bcolonoscop\w*\b",
    "mri": r"\bmri\b|\bmagnetic resonance\b",
    "ct": r"\bct\b|\bcat scan\b|\bct scan\b",
    "blood-work": r"\bblood ?work\b|\bblood tests?\b|\bblood draw\b|\bfasting (blood|test)\b",
    "surgery": r"\bsurger\w*\b|\banesthesia\b|\banaesthesia\b|\boperation\b",
}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


# Patients say "fast" where the documents say "eat and drink", and "how long" where they say "minutes".
EXPAND = {
    "fast": ["eat", "drink", "food"], "fasting": ["eat", "drink", "food"], "hungry": ["eat", "food"],
    "coffee": ["drink"], "tea": ["drink"], "juice": ["drink"], "water": ["drink"], "meal": ["eat", "food"],
    "long": ["minutes", "hour", "takes"], "duration": ["minutes", "hour", "takes"], "length": ["minutes", "hour"],
    "drive": ["driving", "ride"], "driving": ["drive", "ride"], "home": ["ride", "adult"],
    "cancel": ["rescheduling"], "reschedule": ["rescheduling", "cancelling"], "late": ["arrive"],
    "pills": ["medication"], "medicine": ["medication"], "tablets": ["medication"], "drugs": ["medication"],
    "afraid": ["anxious"], "claustrophobic": ["anxious"], "claustrophobia": ["anxious"], "scared": ["anxious"],
}


def tokenize(text: str):
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        out.append(_stem(w))
    return out


def tokenize_query(text: str):
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = tokenize(text)
    for w in words:
        out.extend(_stem(x) for x in EXPAND.get(w, []))
    return out


def detect_procedure(texts):
    """Procedure named in the most recent user text that names one (the last one mentioned wins), or None."""
    for t in reversed(texts):
        found = []
        for name, pat in PROCEDURES.items():
            for m in re.finditer(pat, t, re.I):
                found.append((m.start(), name))
        if found:
            return max(found)[1]
    return None


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.chunks = []
        for path in sorted(kb_dir.glob("*.md")):
            doc = path.stem
            title, section, body = "", None, []
            def flush():
                if section and body:
                    text = " ".join(body).strip()
                    if text:
                        self.chunks.append({"doc": doc, "title": title, "section": section, "text": text})
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                elif line.startswith("## "):
                    flush()
                    section, body = line[3:].strip(), []
                elif section and line.strip() and not line.startswith("Fictional demo content"):
                    body.append(line.strip())
            flush()
        self._bm25 = BM25Okapi([tokenize(f"{c['title']} {c['section']} {c['text']}") for c in self.chunks])

    def search(self, query: str, procedure=None, k: int = 4, min_score: float = 0.8):
        """Top-k chunks. If a procedure is known, only that document plus the general one."""
        q = tokenize_query(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in ranked:
            c = self.chunks[i]
            if procedure and c["doc"] not in (procedure, "general"):
                continue
            if scores[i] < min_score:
                break
            hits.append({**c, "score": round(float(scores[i]), 2)})
            if len(hits) == k:
                break
        return hits
