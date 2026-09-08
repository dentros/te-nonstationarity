"""Check that every count and the percentage written beside it agree.

The manuscript repeatedly writes a rate in two forms in one sentence: "61 of 2,000" and "3.05%",
"4 of 40, 10.0%". Those are the same claim twice, so they must agree arithmetically, and an edit
that changes one without the other is the exact kind of drift no reader would catch. This is an
invariant over the text alone: it needs no stored results, and it holds whatever the experiments
say.

The pairing is deliberately narrow. A count and a percentage count as the same claim only when
they sit within a short span with no sentence break between them, which is how the paper writes
them; widening it produces pairs that were never meant to be equal.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

NUM = r"\$?([0-9]{1,6}(?:\{,\})?[0-9]*)\$?"
# A count, then the percentage that restates it, joined by nothing more than punctuation.
#
# The span between them has to be this narrow. A first attempt allowed up to 80 characters of
# prose, which paired "22 of 100 seeds and 440 pairs, whose rate of 6.4%" and every row of the
# gate table, where "5 of 6" is a threshold and the percentage beside it is a rate: 10 false
# alarms in 27 pairs, which is a check nobody would keep reading. The paper restates a count as a
# percentage only by writing them adjacent, separated by a comma, an equals sign, an opening
# parenthesis or a table column break.
PAT = re.compile(NUM + r"\s*(?:of|out of|/)\s*(?:the\s+)?" + NUM +
                 r"\s*(?:,|=|\(|&|~)\s*\$?\(?([0-9]+(?:\.[0-9]+)?)\\%")
TOL = 0.06        # percentage points; the paper rounds to two decimals at most


def sources() -> list[Path]:
    return (sorted((ROOT / "sections").glob("*.tex"))
            + sorted((ROOT / "tables").glob("*.tex"))
            + [ROOT / "main.tex"])


def main() -> None:
    checked = 0
    bad: list[str] = []
    for path in sources():
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in PAT.finditer(text):
            a = float(m.group(1).replace("{,}", ""))
            b = float(m.group(2).replace("{,}", ""))
            pct = float(m.group(3))
            if b == 0 or a > b:
                continue
            checked += 1
            got = a / b * 100.0
            if abs(got - pct) > TOL:
                line = text[:m.start()].count(chr(10)) + 1
                span = " ".join(m.group(0).split())
                bad.append(f"{path.name}:{line}  {m.group(1)}/{m.group(2)} = {got:.2f}% "
                           f"but the text writes {pct}%\n     {span[:150]}")

    print(f"count/percentage pairs checked: {checked}")
    if bad:
        print(f"DISAGREEMENTS: {len(bad)}")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print("all agree")


if __name__ == "__main__":
    main()
