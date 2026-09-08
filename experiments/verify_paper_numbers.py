"""Check every quantitative claim in the manuscript against the stored results.

A figure can drift away from the data it came from, and prose review is a poor instrument for
finding that: the number reads correctly whatever it says. This script does the check
mechanically instead.

It extracts every percentage and every "m of n" count from the LaTeX sources, then searches all
result JSONs for a value that matches, either directly or as a ratio of two stored integers. What
comes back is one of:

    TRACED     a stored value matches, and the file and key are named
    UNTRACED   no stored value matches, so the number is either a parameter, prose, or fabricated

UNTRACED is not by itself an error. Sample sizes, hyperparameters and round counts are legitimately
not results. The point is that the list is short enough to read, so that anything on it is there
because someone decided it should be, not because nobody looked.

Run from this directory with any interpreter that has no dependencies beyond the standard library:
    py -3 verify_paper_numbers.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTIONS = HERE.parent / "sections"
MAIN = HERE.parent / "main.tex"
TABLES = HERE.parent / "tables"
RESULTS = HERE / "results"

TOL = 0.0006          # a paper writing 4.20% should match a stored 0.0420 within rounding

# Numbers that are inputs rather than findings. Listing them explicitly keeps the report short
# without hiding anything: each entry is a decision that these are protocol, not results.
PARAMETERS = {
    0.05,       # nominal alpha
    0.02,       # epsilon floor
    0.1, 0.95,  # learning rate, discount
    0.75,       # mpcr
    0.9995,     # epsilon decay
}

# Figures that are legitimately not results, each with the reason. This list is the gate: anything
# untraced and not named here is a number that entered the manuscript without a source.
ACCEPTED_UNTRACED = {
    "22 of 100": "seeds passing the >=5-of-6 stationarity gate, n_seeds_passing in "
                 "gate_threshold_summary.json; a count of units, not a rate, so no stored "
                 "ratio matches it",
}

# Numbers the manuscript computes rather than stores. Each was verified once, by recomputation,
# and the derivation is recorded here so the next audit does not repeat the arithmetic. A number
# belongs here only if its derivation is written out and was actually run; the entry is the
# evidence, not a way to shorten the report.
DERIVED = {
    0.777: "worst within-block relative fall in epsilon at 4 blocks, from 1.0 * 0.9995^t "
           "floored at 0.02 over 12,000 rounds: recomputed as 77.7%",
    0.527: "the same at 8 blocks: recomputed as 52.7%",
    0.171: "the same at 32 blocks: recomputed as 17.1%",
    0.217: "1 - fraction_of_genuine_links_surviving_that_cutoff (0.783333) in "
           "magnitude_threshold_summary.json",
}


# A percentage in the paper can only legitimately match a stored rate. Matching it against any
# number at all produces nonsense such as "100% traces to seeds[1]" or "99.9% traces to an entropy
# of 0.999 bits", which is worse than no check because it manufactures false confidence.
RATE_KEYS = ("fraction", "rate", "significant", "stationary", "recovered", "proportion",
             "wilson", "_ci", "interval")
NOT_RATES = ("bits", "phi", "autonomy", "fitness", "ci95", "seeds", "rounds",
             "sd", "std", "min", "max", "alpha", "decay", "mpcr", "gamma", "surrogates",
             "action_entropy", "entropy_first", "entropy_last", "entropy_tail")


def _is_rate_path(path: str) -> bool:
    low = path.lower()
    if any(bad in low for bad in NOT_RATES):
        return False
    return any(good in low for good in RATE_KEYS)


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """The 95% Wilson score interval, standard library only so this script keeps no dependency."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (centre - half, centre + half)


def collect_values(obj, out: dict[float, list[str]], path: str = "",
                   wilson: dict[float, list[str]] | None = None) -> None:
    """Stored rates, plus every ratio of a significant-count to its pair-count.

    Wilson bounds go into a separate pool. They are dense in [0, 1], so admitting them to the
    main pool lets any percentage find a match: 77.7%, which comes from the exploration
    schedule and from no result at all, matched the upper bound of an unrelated 167/200 the
    first time this was tried. A bound is therefore only offered for a number the manuscript
    writes inside an interval, which is the only place the paper ever quotes one.
    """
    if wilson is None:
        wilson = {}
    if isinstance(obj, dict):
        ints = {k: v for k, v in obj.items() if isinstance(v, int) and not isinstance(v, bool)}
        for num_key in ("n_significant", "n_sig", "n_significant_pairs",
                        "kpss_fails_to_reject_stationarity", "adf_rejects_unit_root"):
            for den_key in ("n_pairs", "n_series", "n_total"):
                if num_key in ints and den_key in ints and ints[den_key]:
                    out.setdefault(ints[num_key] / ints[den_key], []).append(
                        f"{path}: {ints[num_key]}/{ints[den_key]}")
        # The positive control is reported as a total over seeds that no single key holds, so it is
        # summed here rather than left permanently untraceable.
        if "per_seed" in obj and isinstance(obj["per_seed"], list):
            for key in ("te_burnin_real_n_sig", "te_noburnin_real_n_sig"):
                vals = [r.get(key) for r in obj["per_seed"] if isinstance(r, dict)]
                if vals and all(isinstance(v, int) for v in vals):
                    total = sum(vals)
                    out.setdefault(float(total), []).append(f"{path}: sum({key}) = {total}")
                    # Six structurally connected pairs per seed is the denominator the text uses.
                    denom = 6 * len(vals)
                    out.setdefault(total / denom, []).append(
                        f"{path}: sum({key})/{denom} = {total}/{denom}")
        # Confidence-interval bounds are quoted throughout and stored nowhere, so every one of
        # them landed on the untraced list and had to be recomputed by hand. They are a
        # deterministic function of a stored count and its denominator, so they are derived here
        # instead. Wilson without continuity correction is what the paper reports.
        for num_key in ("n_significant", "n_sig", "n_significant_pairs"):
            for den_key in ("n_pairs", "n_series", "n_total"):
                if num_key in ints and den_key in ints and ints[den_key]:
                    for bound in _wilson(ints[num_key], ints[den_key]):
                        wilson.setdefault(bound, []).append(
                            f"{path}: Wilson bound of {ints[num_key]}/{ints[den_key]}")

        for k, v in obj.items():
            collect_values(v, out, f"{path}.{k}" if path else k, wilson)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:400]):
            collect_values(v, out, f"{path}[{i}]", wilson)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if _is_rate_path(path) and 0.0 <= float(obj) <= 1.0:
            out.setdefault(float(obj), []).append(path)


def load_all_values() -> tuple[dict[float, list[str]], dict[float, list[str]]]:
    values: dict[float, list[str]] = {}
    wilson: dict[float, list[str]] = {}
    for f in sorted(RESULTS.glob("*.json")):
        try:
            collect_values(json.load(open(f, encoding="utf-8")), values, f.name, wilson)
        except (json.JSONDecodeError, OSError):
            pass
    for f in sorted(RESULTS.glob("*.jsonl")):
        try:
            with open(f, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if line.strip() and i < 400:
                        collect_values(json.loads(line), values, f"{f.name}[{i}]", wilson)
        except (json.JSONDecodeError, OSError):
            pass
    return values, wilson


def in_interval(text: str, start: int, end: int) -> bool:
    """Whether the match at [start, end) sits inside a bracketed interval on its own line.

    The paper quotes a confidence bound only as one end of "[a\%, b\%]". Requiring that shape
    keeps the dense pool of Wilson bounds from matching numbers that are not bounds at all.
    """
    nl = chr(10)
    line_start = text.rfind(nl, 0, start) + 1
    line_end = text.find(nl, end)
    line = text[line_start:line_end if line_end != -1 else len(text)]
    off = start - line_start
    open_b = line.rfind("[", 0, off)
    if open_b == -1:
        # An interval may be broken across the line end by wrapping; allow a bracket just before.
        prev_start = text.rfind(nl, 0, max(line_start - 1, 0)) + 1
        tail = text[prev_start:line_start]
        return "[" in tail and "]" not in tail.split("[")[-1]
    return "]" not in line[open_b:off]


def find(target: float, values: dict[float, list[str]]) -> str | None:
    """A stored rate matching the target. Prefers a summary-level match over a per-seed one, so
    the report names the aggregate the paper is actually quoting."""
    hits = [paths[0] for stored, paths in values.items() if abs(stored - target) < TOL]
    if not hits:
        return None
    hits.sort(key=lambda p: ("per_seed" in p, "[" in p, len(p)))
    return hits[0]


def tex_sources() -> list[Path]:
    return sorted(SECTIONS.glob("*.tex")) + sorted(TABLES.glob("*.tex")) + [MAIN]


def main() -> None:
    values, wilson = load_all_values()
    print(f"Loaded {len(values)} distinct numeric values from {len(list(RESULTS.glob('*.json')))} "
          f"JSON and {len(list(RESULTS.glob('*.jsonl')))} JSONL files.\n")

    pct = re.compile(r"\$?([0-9]+(?:\.[0-9]+)?)\\%\$?")
    frac = re.compile(r"\$?([0-9]{1,4}(?:\{,\})?[0-9]*)\$?\s*(?:of|/)\s*(?:the\s+)?"
                      r"\$?([0-9]{1,4}(?:\{,\})?[0-9]*)\$?")

    traced, untraced = [], []
    for path in tex_sources():
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in pct.finditer(text):
            v = float(m.group(1)) / 100.0
            if v in PARAMETERS:
                continue
            line = text[:m.start()].count("\n") + 1
            hit = find(v, values)
            if hit is None and in_interval(text, m.start(), m.end()):
                hit = find(v, wilson)
            if hit is None:
                for target, why in DERIVED.items():
                    if abs(target - v) < TOL:
                        hit = f"DERIVED: {why}"
                        break
            (traced if hit else untraced).append(
                (f"{path.name}:{line}", f"{m.group(1)}%", hit))
        for m in frac.finditer(text):
            a = float(m.group(1).replace("{,}", ""))
            b = float(m.group(2).replace("{,}", ""))
            if b == 0 or a > b:
                continue
            line = text[:m.start()].count("\n") + 1
            hit = find(a / b, values)
            (traced if hit else untraced).append(
                (f"{path.name}:{line}", f"{m.group(1)} of {m.group(2)}", hit))

    print(f"TRACED to stored results: {len(traced)}")
    for loc, claim, hit in traced:
        print(f"   {loc:46s} {claim:16s} <- {hit}")

    print(f"\nUNTRACED, review each: {len(untraced)}")
    for loc, claim, _ in untraced:
        print(f"   {loc:46s} {claim}")

    # A report nobody must act on is a report nobody reads, so this is a gate. Anything untraced
    # has to be named here with the reason it is not a result; a new entry appearing is a number
    # that entered the manuscript without a source, which is the failure this file exists for.
    unexpected = [(loc, claim) for loc, claim, _ in untraced
                  if claim.strip() not in ACCEPTED_UNTRACED]
    if unexpected:
        print(f"\nUNEXPECTED, not in the accepted list: {len(unexpected)}")
        for loc, claim in unexpected:
            print(f"   {loc:46s} {claim}")
        sys.exit(1)
    print("\nevery untraced figure is one of the accepted non-results")


if __name__ == "__main__":
    main()
