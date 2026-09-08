"""Every file the manuscript needs is inside every package that has to compile.

The three zips are built from an explicit manifest, so a section or figure added to the paper is
not added to them: the manifest has to be edited too. That failure is silent at build time and
loud at the publisher, which is the worst place to find it. This walks the LaTeX source for
everything it inputs or includes and checks each package carries it.

The arXiv package is flat, so a path like sections/08_experimental_validation.tex is satisfied by
a member named 08_experimental_validation.tex. It also deliberately omits main.pdf and
IEEEtran.cls, which is why neither is required here.
"""

from __future__ import annotations

import os
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")

PACKAGES = {
    "IEEEAccess_manuscript.zip": ROOT / "IEEEAccess_manuscript.zip",
    "submission_arXiv_v4.zip": ROOT.parent / "submission_arXiv_v4.zip",
}


def required() -> set[str]:
    need: set[str] = set()
    sources = [ROOT / "main.tex"] + sorted((ROOT / "sections").glob("*.tex"))
    for path in sources:
        text = path.read_text(encoding="utf-8", errors="replace")
        need |= set(INPUT.findall(text))
        need |= set(GRAPHIC.findall(text))
    return need


def satisfied(member_names: set[str], want: str) -> bool:
    """Whether a package member covers this reference, allowing a flat layout and an extension."""
    base = os.path.basename(want)
    for name in member_names:
        member = os.path.basename(name)
        if member == base or member.startswith(base + "."):
            return True
        if name == want or name.startswith(want + "."):
            return True
    return False


def main() -> None:
    need = required()
    print(f"files the LaTeX source references: {len(need)}")
    bad = []
    for label, path in PACKAGES.items():
        if not path.exists():
            bad.append(f"{label} does not exist")
            continue
        members = set(zipfile.ZipFile(path).namelist())
        missing = sorted(w for w in need if not satisfied(members, w))
        print(f"  {label}: {len(members)} members, missing {len(missing)}")
        for w in missing:
            bad.append(f"{label} is missing {w}")
    if bad:
        print(f"INCOMPLETE PACKAGES: {len(bad)}")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print("every package carries everything the manuscript inputs or includes")


if __name__ == "__main__":
    main()
