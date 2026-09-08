"""No summarizing section may state a percentage the experimental section does not.

The abstract, introduction, discussion and conclusion report results; they do not produce them.
Every percentage in those four therefore has to appear in Section IV, where the measurement and
its sample size are given. A figure that appears only in a summary is either a rounding that
drifted or a number with no measurement behind it, and both look identical to a reader.

This caught three roundings that had drifted apart: the gate rate written 6.36% in Section IV and
6.4% in the introduction, the within-run ablation written 93.83% and 93.8%, and the non-monotone
result written 31.75% and 31.8%. None was wrong. All three were the same quantity wearing two
faces in two places, which is the shape of the inconsistency this project has been asked about
most often.

Trailing-zero variants count as the same figure, so 5.5% matches 5.50%. Nothing else does: a
summary that rounds 6.36% to 6.4% has to say 6.36%.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PCT = re.compile(r"([0-9]+(?:\.[0-9]+)?)" + re.escape(chr(92)) + "%")


def variants(n: str) -> set[str]:
    return {n, n.rstrip("0").rstrip("."), n + "0", n + "00"}


def main() -> None:
    source = set(PCT.findall(
        (ROOT / "sections" / "08_experimental_validation.tex").read_text(encoding="utf-8")))

    main_tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"begin\{abstract\}(.*?)end\{abstract\}", main_tex, re.S)
    if m is None:
        print("could not locate the abstract in main.tex")
        sys.exit(1)

    targets = [("abstract", m.group(1))]
    for name in ("01_introduction", "09_discussion", "10_conclusion"):
        targets.append((name, (ROOT / "sections" / f"{name}.tex").read_text(encoding="utf-8")))

    bad = []
    for name, text in targets:
        for n in sorted(set(PCT.findall(text))):
            if not (variants(n) & source):
                bad.append(f"{name}: {n}% appears in no form in Section IV")
        print(f"  {name}: {len(set(PCT.findall(text)))} distinct percentages")

    if bad:
        print(f"NOT FOUND IN SECTION IV: {len(bad)}")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print("every percentage in the summarizing sections appears in Section IV")


if __name__ == "__main__":
    main()
