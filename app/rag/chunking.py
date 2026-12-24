"""
Chunking strategy: split by section FIRST, then by sentence within each
section, with a small sentence overlap between chunks. Splitting by section
first keeps each chunk topically coherent -- and, crucially, keeps different
procedures that share one source page (colonoscopy vs virtual colonoscopy vs
flexible sigmoidoscopy) in separate chunks, each labelled with its own heading.

Sections start at: markdown "## " lines (the source URL), question headings
ending in "?", "For a/an ...:" sub-headings, and a list of known plain-line
headings from the fetched source pages. Add to KNOWN_HEADINGS when you add
documents whose headings are plain lines.
"""

import re

KNOWN_HEADINGS = {h.lower() for h in (
    # CT (Stanford)
    "Before the Computed Tomography (CT) Scan", "Before the Procedure",
    # MRI (MedlinePlus)
    "Alternative Names", "How the Test is Performed", "How to Prepare for the Test",
    "How the Test will Feel", "Why the Test is Performed", "Normal Results",
    "What Abnormal Results Mean", "Risks",
    # Outpatient surgery (MedlinePlus)
    "The day of your surgery - adult", "The night before your surgery",
    "What to Expect Before Surgery", "What to Expect on the day of Surgery",
    "What to Expect After Surgery", "What to Expect Going Home",
    "Medicines", "Washing Your Skin", "Eating and Drinking Before Surgery",
    "Symptoms to Report", "What you Should Pack",
)}

SUBHEADING_RE = re.compile(r"^For (?:a|an) [^.]{3,100}:$")


def split_into_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    # Split after a sentence-ending punctuation mark followed by whitespace.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def classify_heading(line: str):
    """Return 'sub', 'major', or None for a plain line of the document."""
    s = line.strip()
    if not s or len(s) > 160:
        return None
    if SUBHEADING_RE.match(s):
        return "sub"
    if s.endswith("?") or s.lower() in KNOWN_HEADINGS:
        return "major"
    return None


def split_into_sections(markdown_text: str) -> list[tuple[str, str]]:
    """
    Returns (label, body) pairs. The label is "Source: URL | section | sub-section"
    with the parts that exist. The top-level "# Title" line is skipped.
    """
    sections = []
    source = ""
    major = ""
    sub = ""
    body = []

    def label() -> str:
        return " | ".join(p for p in (source, major, sub.rstrip(":")) if p)

    def flush():
        text = "\n".join(body).strip()
        if text:
            sections.append((label(), text))
        body.clear()

    for line in markdown_text.strip().split("\n"):
        if line.startswith("## "):
            flush()
            source = line.lstrip("#").strip()
            major = ""
            sub = ""
        elif line.startswith("# "):
            continue  # skip the top-level title
        else:
            kind = classify_heading(line)
            if kind == "major":
                flush()
                major = line.strip()
                sub = ""
            elif kind == "sub":
                flush()
                sub = line.strip()
            else:
                body.append(line)
    flush()
    return sections


def chunk_document(markdown_text: str, sentences_per_chunk: int = 3, overlap: int = 1) -> list[str]:
    """
    Returns a flat list of chunk strings, each prefixed with its section
    label for context (a chunk that just says "You do not need anesthesia"
    is meaningless -- and dangerous -- without knowing WHICH test it is about).
    """
    chunks = []
    step = max(sentences_per_chunk - overlap, 1)

    for header, body in split_into_sections(markdown_text):
        sentences = split_into_sentences(body)
        for i in range(0, len(sentences), step):
            group = sentences[i : i + sentences_per_chunk]
            if not group:
                continue
            text = " ".join(group)
            chunks.append(f"{header}: {text}" if header else text)
            if i + sentences_per_chunk >= len(sentences):
                break

    return chunks
