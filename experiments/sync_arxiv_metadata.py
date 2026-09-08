"""Render the manuscript's abstract as the plain text arXiv needs, and check the metadata file.

ARXIV_METADATA.txt exists so the arXiv replacement's title, abstract and comments can be pasted
without retyping. That only helps while it matches the manuscript. On 2026-09-08 it did not: it
carried an abstract from an earlier revision, quoting a titration result of 82.5% against 48.5%
that the paper no longer reports, and a page count of 26 for a 28-page document. Uploading the
package would have replaced the source and left that abstract live on the listing.

Run with --write to regenerate the file's abstract and page count from the manuscript. Run with no
arguments to check, which is what the guard does.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
META = ROOT / "ARXIV_METADATA.txt"


def plain_abstract() -> str:
    """The abstract as a reader sees it: no control words, no math delimiters, one paragraph."""
    text = (ROOT / "main.tex").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"begin\{abstract\}(.*?)end\{abstract\}", text, re.S)
    if m is None:
        raise SystemExit("could not locate the abstract in main.tex")
    body = m.group(1)
    body = body.replace(r"\%", "%").replace("~", " ").replace(r"\,", "")
    body = re.sub(r"\\times\s*10\^\{(-?[0-9]+)\}", r"x 10^\1", body)
    body = re.sub(r"\\[a-zA-Z]+\*?", " ", body)
    body = re.sub(r"\{,\}", ",", body)
    for ch in "{}$\\":
        body = body.replace(ch, "")
    return " ".join(body.split())


def page_count() -> int | None:
    pdf = ROOT / "main.pdf"
    if not pdf.exists():
        return None
    try:
        out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True,
                             timeout=30).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"^Pages:\s*([0-9]+)", out, re.M)
    return int(m.group(1)) if m else None


def stored_abstract(meta: str) -> str:
    m = re.search(r"ABSTRACT[^\n]*\n-+\n(.*?)\n\s*\n", meta, re.S)
    return " ".join(m.group(1).split()) if m else ""


def main() -> None:
    want = plain_abstract()
    pages = page_count()
    meta = META.read_text(encoding="utf-8", errors="replace")
    problems = []

    have = stored_abstract(meta)
    if have != want:
        problems.append("the abstract in ARXIV_METADATA.txt is not the manuscript's abstract")

    title = re.search(r"TITLE\n-+\n(.*?)\n", meta)
    tex_title = re.search(r"\\title\{(.*?)\}", (ROOT / "main.tex").read_text(encoding="utf-8"),
                          re.S)
    if title and tex_title:
        if " ".join(title.group(1).split()) != " ".join(tex_title.group(1).split()):
            problems.append("the title in ARXIV_METADATA.txt is not the manuscript's title")

    # Every page count in the file, not only the first: the comments field and the note recording
    # that the arXiv package compiles standalone each carry one, and fixing only the first left
    # the second reading 26 for a 28-page document.
    stated = [(m.group(1), m.start()) for m in re.finditer(r"\b([0-9]+) pages", meta)]
    if pages is not None:
        wrong = [n for n, _ in stated if int(n) != pages]
        if wrong:
            problems.append(f"page counts {wrong} appear in the file; the PDF has {pages}")

    if "--write" in sys.argv:
        if have:
            meta = meta.replace(have, want, 1)
        if pages is not None:
            meta = re.sub(r"\b[0-9]+ pages", f"{pages} pages", meta)
        meta = re.sub(r"ABSTRACT\s*\([0-9]+ words",
                      f"ABSTRACT  ({len(want.split())} words", meta, count=1)
        META.write_text(meta, encoding="utf-8")
        print(f"rewritten: abstract {len(want.split())} words, {pages} pages")
        return

    print(f"manuscript abstract: {len(want.split())} words, PDF {pages} pages")
    if problems:
        print(f"STALE: {len(problems)}")
        for p in problems:
            print("  " + p)
        print("  fix with: py -3 experiments/sync_arxiv_metadata.py --write")
        sys.exit(1)
    print("ARXIV_METADATA.txt matches the manuscript")


if __name__ == "__main__":
    main()
