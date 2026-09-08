"""Nothing that ships to a reader may narrate this project's own history.

The supplementary archive carries every experiment script, so their docstrings and rationales are
read by whoever opens it. Those texts exist to explain why a check or a module is there, and the
technical reason does that better than an account of the authors' process. Editorial history, in
particular, is not something a submission should volunteer about itself.

This file scans itself along with the rest. Its own list of trigger phrases would obviously match,
so that one assignment is blanked before scanning; everything else here, this docstring included,
is held to the same rule as the files it checks. Excluding the whole file instead was the first
attempt and it was wrong: the exclusion hid a docstring that quoted the very phrases the check
exists to remove, and the file ships.

The internal documents are the exception by design. They exist to carry this material, and
build_packages.py keeps them out of every archive.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Phrases that describe this project's process rather than the work. Kept narrow on purpose: a
# broad list would flag "the test rejects" and be ignored within a week.
PATTERNS = [
    (r"\bsurvey\b", "calls the work a survey, or refers to its survey origin"),
    (r"rounds? of review", "counts review rounds"),
    (r"\breview round\b", "counts review rounds"),
    (r"\btwenty rounds\b", "counts review rounds"),
    (r"\bhostile\b", "names an internal working file"),
    (r"\breferee\b", "speculates about the referee"),
    (r"shipped a number", "recounts a past reporting failure"),
    (r"caught by a reader", "recounts a past reporting failure"),
    (r"we fell into", "self-criticism"),
    (r"did not anticipate", "self-criticism"),
    (r"our own earlier", "self-criticism"),
    (r"desk reject", "refers to a previous submission's outcome"),
    (r"reject(?:ed|ion) (?:by|from)", "refers to a previous submission's outcome"),
]

def shipping_files() -> list[Path]:
    """What build_packages.py puts in the supplementary archive: scripts and the local README."""
    files = sorted(HERE.glob("*.py"))
    readme = HERE / "README.md"
    if readme.exists():
        files.append(readme)
    return files


def scannable(path: Path) -> str:
    """The file's text with this module's own trigger list blanked out.

    Only the PATTERNS assignment is removed, and only in this file. Everything else, including
    this module's docstring, is scanned like any other shipping file.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.name != Path(__file__).name:
        return text
    tree = ast.parse(text)
    for node in tree.body:
        targets = getattr(node, "targets", [])
        if any(getattr(t, "id", None) == "PATTERNS" for t in targets):
            lines = text.splitlines(keepends=True)
            start, end = node.lineno - 1, node.end_lineno
            return "".join(("\n" if start <= i < end else ln)
                           for i, ln in enumerate(lines))
    return text


def main() -> None:
    findings = []
    for path in shipping_files():
        text = scannable(path)
        for pattern, why in PATTERNS:
            for m in re.finditer(pattern, text, re.I):
                line = text[:m.start()].count(chr(10)) + 1
                context = " ".join(text[max(0, m.start() - 50):m.start() + 60].split())
                findings.append(f"{path.name}:{line}  {why}\n     ...{context}")

    print(f"files checked: {len(shipping_files())}")
    if findings:
        print(f"INTERNAL NARRATIVE IN SHIPPING FILES: {len(findings)}")
        for f in findings:
            print("  " + f)
        sys.exit(1)
    print("no shipping file narrates the project's own history")


if __name__ == "__main__":
    main()
