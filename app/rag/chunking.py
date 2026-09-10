"""
Chunking strategy: split by markdown section (## headers) first, THEN by
sentence within each section, with a small sentence overlap between
chunks. Splitting by section first keeps each chunk topically coherent
(e.g. never mixes "day before" instructions with "day of" instructions
in one chunk) -- sentence-aware chunking alone doesn't guarantee that.
"""

import re


def split_into_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    # Split after a sentence-ending punctuation mark followed by whitespace.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def split_into_sections(markdown_text: str) -> list[tuple[str, str]]:
    """
    Returns a list of (header, body) pairs. The top-level "# Title" line
    is skipped as a header (it's not useful context on its own); "##"
    subheaders become the section header for everything under them.
    """
    lines = markdown_text.strip().split("\n")
    sections = []
    current_header = ""
    current_body_lines = []

    for line in lines:
        if line.startswith("## "):
            if current_body_lines:
                sections.append((current_header, "\n".join(current_body_lines).strip()))
            current_header = line.lstrip("#").strip()
            current_body_lines = []
        elif line.startswith("# "):
            continue  # skip the top-level title
        else:
            current_body_lines.append(line)

    if current_body_lines:
        sections.append((current_header, "\n".join(current_body_lines).strip()))

    return [(h, b) for h, b in sections if b]


def chunk_document(markdown_text: str, sentences_per_chunk: int = 3, overlap: int = 1) -> list[str]:
    """
    Returns a flat list of chunk strings, each prefixed with its section
    header for context (helps retrieval -- a chunk that just says "Take
    the second dose at the time instructed" is meaningless without
    knowing it's from "The morning of").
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
