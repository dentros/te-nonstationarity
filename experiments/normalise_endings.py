"""Normalise the LaTeX sources to LF, once, at the audit baseline.

Three of the section files became wholly CRLF through earlier scripted edits while the rest
stayed LF. LaTeX does not care, but the audit does, for two reasons. Diffs on a mixed-ending
file are unreadable, which defeats the point of committing one claim at a time. And a file that
is CRLF throughout is one careless LF-only write away from carrying a lone carriage return,
which is the exact corruption signature that put five broken \\ref commands into a shipped PDF.

This rewrites CRLF to LF and changes nothing else. It verifies that by comparing the two
versions with all line endings stripped: if those differ by a single character it refuses to
write. Run once; the guard checks the invariant thereafter.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CR, LF = chr(13), chr(10)


def normalise(path: Path) -> tuple[int, bool]:
    """Return (lines converted, whether the file was rewritten)."""
    raw = io.open(path, "rb").read().decode("utf-8")
    if CR not in raw:
        return 0, False

    fixed = raw.replace(CR + LF, LF).replace(CR, LF)

    # Content check: identical once every ending is removed, or we do not touch the file.
    if raw.replace(CR, "").replace(LF, "") != fixed.replace(LF, ""):
        raise SystemExit(f"REFUSING to write {path.name}: content would change, not just endings")

    io.open(path, "wb").write(fixed.encode("utf-8"))
    return raw.count(CR + LF), True


def main() -> int:
    targets = sorted((ROOT / "sections").glob("*.tex")) + \
        sorted((ROOT / "tables").glob("*.tex")) + [ROOT / "main.tex"]

    total = 0
    for p in targets:
        n, written = normalise(p)
        if written:
            print(f"  {p.name:38s} {n:4d} CRLF -> LF")
            total += n

    print(f"\n{total} line endings normalised across {len(targets)} files."
          if total else "\nAlready LF throughout; nothing to do.")

    # Post-condition the guard will keep enforcing.
    leftover = sum(io.open(p, "rb").read().count(CR.encode()) for p in targets)
    print(f"carriage returns remaining: {leftover}")
    return 1 if leftover else 0


if __name__ == "__main__":
    sys.exit(main())
