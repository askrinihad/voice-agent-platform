"""
Run: python -m app.rag.fetch_sources

Fetches real prep-instruction pages from real, cited medical sources and
saves the extracted text locally, replacing the paraphrased placeholder
docs. Run this YOURSELF -- I (Claude) can write this script, but can't
persist scraped copyrighted web content into files I create; running it
is your own act of fetching pages you're choosing to visit, same as
opening them in a browser and saving the text yourself.

IMPORTANT -- before committing the OUTPUT of this script to a public
GitHub repo: the fetched text is real copyrighted content (MedlinePlus,
Stanford Health Care, ASA), not something you're licensed to redistribute
publicly. Recommended: add data/medical_prep_docs/*.md (except README.md)
to .gitignore, so this script + the source URLs are public, but the
actual fetched text stays local-only. See ARCHITECTURE.md.
"""

import os
import requests
from bs4 import BeautifulSoup

# Real, verified URLs (checked via web search before writing this script).
# Some procedures cite more than one page.
SOURCES = {
    "colonoscopy": [
        "https://medlineplus.gov/colonoscopy.html",
    ],
    "mri_with_contrast": [
        "https://medlineplus.gov/ency/article/003796.htm",
    ],
    "ct_with_contrast": [
        "https://stanfordhealthcare.org/medical-tests/c/ct-scan/procedures/before.html",
    ],
    "outpatient_surgery_general_anesthesia": [
        "https://medlineplus.gov/ency/patientinstructions/000578.htm",
        "https://medlineplus.gov/ency/patientinstructions/000371.htm",
    ],
    "fasting_blood_work": [
        "https://medlineplus.gov/lab-tests/how-to-prepare-for-a-lab-test",
    ],
}


def extract_main_text(html: str) -> str:
    """
    Strip navigation/header/footer/script/style clutter, keep the
    readable article text. This is a reasonable general-purpose
    heuristic, NOT perfect for every site -- always spot-check the
    output (see main() below) rather than trusting it blindly.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["nav", "header", "footer", "script", "style", "aside", "form"]):
        tag.decompose()

    # Prefer a <main> or <article> tag if the page has one -- usually
    # the actual content, skipping sidebars/menus more reliably.
    main = soup.find("main") or soup.find("article") or soup.find("body")
    if main is None:
        return ""

    text = main.get_text(separator="\n")
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]  # drop empty lines
    return "\n".join(lines)


def fetch_and_save(procedure_name: str, urls: list[str], output_dir: str):
    combined_text = f"# {procedure_name.replace('_', ' ').title()}\n\n"

    for url in urls:
        print(f"  Fetching {url} ...")
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (personal research project)"}, timeout=15)
        response.raise_for_status()
        text = extract_main_text(response.text)
        combined_text += f"## Source: {url}\n\n{text}\n\n"

    output_path = os.path.join(output_dir, f"{procedure_name}.md")
    with open(output_path, "w") as f:
        f.write(combined_text)
    print(f"  Saved -> {output_path} ({len(combined_text)} chars)")


def main():
    output_dir = "data/medical_prep_docs"
    for procedure_name, urls in SOURCES.items():
        print(f"{procedure_name}:")
        fetch_and_save(procedure_name, urls, output_dir)
        print()

    print("Done. IMPORTANT: spot-check each file -- automated extraction")
    print("can pull in leftover junk (cookie banners, related-article")
    print("lists, etc.) depending on the site's HTML structure. Clean up")
    print("anything that isn't actual prep-instruction content before")
    print("re-running the indexer (python -m app.rag.index).")


if __name__ == "__main__":
    main()
