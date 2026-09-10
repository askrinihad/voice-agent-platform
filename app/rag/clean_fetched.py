"""
Run: python -m app.rag.clean_fetched

Strips known junk (site navigation, reference lists, "related topics"
link directories) out of the files fetched by fetch_sources.py, using
marker-based trimming: keep only the text between a known START marker
(where real content begins) and END marker(s) (where junk begins).

These markers are short structural section labels from the source pages
(e.g. "References", "Alternative Names") -- used here purely to find
where to cut, not reproduced as content themselves.

Some files have MULTIPLE "## Source:" blocks (multi-page fetches) --
this trims junk from EACH block independently, not just the last one.
"""

import os
import re

DOCS_DIR = "data/medical_prep_docs"

# For each file: junk-section markers. Everything from the FIRST match
# of any of these strings (within each "## Source:" block) to the next
# "## Source:" line (or end of file) gets cut.
JUNK_MARKERS_PER_FILE = {
    "fasting_blood_work.md": ["References"],
    "outpatient_surgery_general_anesthesia.md": ["Alternative Names", "References"],
    "mri_with_contrast.md": ["Alternative Names"],
    "ct_with_contrast.md": ["Previous Section"],
    "colonoscopy.md": ["Start Here"],
}

# Some files also have junk at the very START of a source block (site
# nav, in-page table of contents) -- keep only from this marker onward.
KEEP_FROM_MARKER_PER_FILE = {
    "ct_with_contrast.md": "Before the Computed Tomography (CT) Scan",
    "colonoscopy.md": "What are colonoscopy and flexible sigmoidoscopy?",
}


def clean_text(text: str, filename: str) -> str:
    junk_markers = JUNK_MARKERS_PER_FILE.get(filename, [])
    keep_from = KEEP_FROM_MARKER_PER_FILE.get(filename)

    # Split into blocks by "## Source:" so multi-source files are
    # trimmed independently -- otherwise cutting at the FIRST
    # "References" in the whole file would wrongly delete the second
    # source's real content too.
    blocks = re.split(r"(?=## Source:)", text)
    cleaned_blocks = []

    for block in blocks:
        cleaned = block

        if keep_from and keep_from in cleaned:
            idx = cleaned.index(keep_from)
            # Keep the "## Source: ..." header line, then jump to the marker.
            header_end = cleaned.index("\n", cleaned.index("## Source:")) if "## Source:" in cleaned else 0
            header = cleaned[:header_end] if header_end else ""
            cleaned = (header + "\n\n" + cleaned[idx:]) if header else cleaned[idx:]

        cut_positions = [cleaned.index(m) for m in junk_markers if m in cleaned]
        if cut_positions:
            cleaned = cleaned[: min(cut_positions)]

        cleaned_blocks.append(cleaned.rstrip())

    result = "\n\n".join(b for b in cleaned_blocks if b.strip())

    # Fix the mangled non-breaking-space encoding artifact seen in fetched text.
    result = result.replace("Â", " ")
    result = re.sub(r" {2,}", " ", result)  # collapse any resulting double spaces

    return result


def main():
    for filename in JUNK_MARKERS_PER_FILE:
        path = os.path.join(DOCS_DIR, filename)
        if not os.path.exists(path):
            print(f"  Skipping {filename} (not found)")
            continue

        with open(path) as f:
            original = f.read()

        cleaned = clean_text(original, filename)

        with open(path, "w") as f:
            f.write(cleaned)

        print(f"{filename}: {len(original)} chars -> {len(cleaned)} chars ({len(original) - len(cleaned)} removed)")

    print("\nDone. Spot-check the files once more before indexing --")
    print("marker-based trimming is more precise than the original")
    print("extraction heuristic, but still worth a quick look.")


if __name__ == "__main__":
    main()