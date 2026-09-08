"""Check that every p-value quoted in the manuscript exists among the stored ones.

What this computes, exactly: each "$p = ...$" in the LaTeX sources is matched, within 6% relative
tolerance, against the summary-level p-values in results/*.json. What it does NOT compute is
whether a given p is the RIGHT one for the sentence it sits in; a p that belongs to another
experiment still matches. It is therefore a check against invented and mistyped values, not
against misattributed ones, and its PASS should be read that way and no wider.

Two design choices carry the check.

Per-seed and per-pair arrays are excluded. Including them puts 2,436 values in the pool, dense
enough in [0, 1] that almost any number matches something, which is a rubber stamp rather than a
check. The summary level holds 186, and a match there means something.

The tolerance is relative, not absolute. The manuscript writes p in scientific notation with one
significant figure, so a stored 5.07e-05 is quoted as 5e-05, and an absolute tolerance would
either reject that or accept everything near zero. The first version of this check used an
absolute floor and passed a manuscript that wrote 0.0001 for a stored 5.07e-05, a factor of two
out and inconsistent with the one-significant-figure convention used everywhere else in the
paper.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"

REL_TOL = 0.06
# A key holding a p-value. The bare ".p" matters: the congestion titration stores its McNemar
# results under that name, and a first version of this pattern required an underscore, so it
# collected none of them and reported nine correct values as missing.
P_KEY = re.compile(r"(_p$|\.p$|_p_|pvalue|p_value)", re.IGNORECASE)


def _round_sig(x: float, sig: int) -> float:
    """x rounded to `sig` significant figures."""
    if x == 0.0:
        return 0.0
    from math import floor, log10
    return round(x, -int(floor(log10(abs(x)))) + (sig - 1))


def significant_figures(mantissa: str) -> int:
    """How many significant figures the manuscript committed to in writing this number.

    "3" is one, "0.03" is one, "0.87" is two, "1.35" is three. Leading zeros are placeholders and
    trailing zeros after a decimal point are significant, which is the usual convention.
    """
    s = mantissa.strip().lstrip("+-")
    if "." in s:
        whole, frac = s.split(".", 1)
        if whole.strip("0") == "":
            return len(frac.lstrip("0")) or 1
        return len(whole) + len(frac)
    return len(s.strip("0")) or 1


def accepts(sig: int, val: float, stored: float) -> bool:
    """Whether a stored p-value is consistent with the way the manuscript wrote it.

    The paper reports p to one significant figure in scientific notation, so a stored 2.63e-09 is
    written "3 \\times 10^{-9}". Judging that by relative tolerance judges the wrong thing: at 6%
    it rejected eight correct values, and loosening it enough to accept them would accept almost
    anything. The test has to be the one the author applied, which is rounding.

    Stated as an equality of rounded values it breaks at the halfway point, where the convention
    itself is ambiguous: a stored 0.4550 is written 0.46 by rounding half away from zero and 0.45
    by the rule Python's round() uses. Stated as a distance it does not: a value written to d
    significant figures must lie within half a unit of the last place it commits to.
    """
    if val == 0.0:
        return stored == 0.0
    from math import floor, log10
    last_place = 10.0 ** (floor(log10(abs(val))) - sig + 1)
    # The halfway case lands exactly on the bound, so the comparison needs room for the binary
    # representation of a decimal that has none: |0.455 - 0.46| evaluates to 0.005000000000000004.
    return abs(stored - val) <= (last_place / 2.0) * (1.0 + 1e-9)


def collect(obj, path: str, name: str, out: dict[float, list[str]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            collect(v, f"{path}.{k}", name, out)
    elif isinstance(obj, list):
        return                      # summary level only; see the module docstring
    elif isinstance(obj, float) and not isinstance(obj, bool):
        if P_KEY.search(path) and 0.0 <= obj <= 1.0:
            out.setdefault(obj, []).append(name + path)


def stored_pvalues() -> dict[float, list[str]]:
    out: dict[float, list[str]] = {}
    for f in sorted(RESULTS.glob("*.json")):
        try:
            collect(json.load(open(f, encoding="utf-8")), "", f.name, out)
        except (json.JSONDecodeError, OSError):
            pass
    return out


def quoted_pvalues() -> list[tuple[str, int, str, float, int]]:
    found: list[tuple[str, int, str, float, int]] = []
    sources = sorted((ROOT / "sections").glob("*.tex")) + [ROOT / "main.tex"]
    plain = re.compile(r"^([0-9]*\.?[0-9]+)$")
    sci = re.compile(r"^([0-9]*\.?[0-9]+)\s*\\times\s*10\^\{(-?[0-9]+)\}$")
    for path in sources:
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\$p\s*=\s*([^$]+)\$", text):
            expr = m.group(1).strip()
            a, b = plain.match(expr), sci.match(expr)
            if a:
                val = float(a.group(1))
                sig = significant_figures(a.group(1))
            elif b:
                val = float(b.group(1)) * 10 ** int(b.group(2))
                sig = significant_figures(b.group(1))
            else:
                continue            # an inequality or a symbolic expression, not a value
            line = text[:m.start()].count(chr(10)) + 1
            found.append((path.name, line, expr, val, sig))
    return found


def main() -> None:
    stored = stored_pvalues()
    quoted = quoted_pvalues()
    missing = []
    for name, line, expr, val, sig in quoted:
        if not any(accepts(sig, val, s) for s in stored):
            near = sorted(stored, key=lambda s: abs(s - val))[:2]
            missing.append(f"{name}:{line}  p = {expr} (= {val:.3g}); "
                           f"nearest stored {', '.join(f'{n:.3g}' for n in near)}")

    print(f"stored summary p-values: {len(stored)}")
    print(f"p-values quoted in the manuscript: {len(quoted)}")
    if missing:
        print(f"NOT FOUND AMONG STORED VALUES: {len(missing)}")
        for m in missing:
            print("  " + m)
        sys.exit(1)
    print("every quoted p-value matches a stored one")


if __name__ == "__main__":
    main()
