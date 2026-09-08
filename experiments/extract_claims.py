"""Inventory every checkable claim in the manuscript, section by section.

`verify_paper_numbers.py` checks that numbers trace to stored results. That is necessary and not
sufficient: a paper can have every number traceable and still assert a comparison the data does
not support, or say two incompatible things in two sections. This script builds the list those
checks need, by pulling out three kinds of sentence:

  NUM   contains a figure, percentage, count or p-value        -> must trace to a result file
  CMP   asserts a comparison or ordering between two things    -> must be supported by a test
  ABS   asserts universality, necessity or impossibility       -> must be true without exception

Output is a TSV, one row per claim, with section, line, kind and the sentence, so that each can
be signed off individually rather than in bulk.

Usage:  python extract_claims.py [--kind NUM] [--section 08]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results" / "claim_inventory.tsv"

# Sentences that assert a relation rather than a value. Kept deliberately broad: a false positive
# costs one line of reading, a false negative is a claim nobody checks.
CMP = re.compile(
    r"\b(more|less|better|worse|stronger|weaker|higher|lower|larger|smaller|greater|"
    r"outperform\w*|exceed\w*|falls? below|rises? above|against|compared|than|"
    r"whereas|while|unlike|rather than|instead of|preferable|prefer\w*)\b", re.I)

ABS = re.compile(
    r"\b(every|all|none|never|always|any|no\s+\w+\s+(?:can|is|are|does|will)|"
    r"cannot|impossible|must|only|entirely|exactly|identical|unaffected|"
    r"indistinguishable|independent of|regardless)\b", re.I)

NUM = re.compile(r"\d")

# LaTeX we do not want to read as prose.
SKIP_ENV = re.compile(r"\\begin\{(tikzpicture|tabular|equation|itemize|figure|table)\*?\}")
END_ENV = re.compile(r"\\end\{(tikzpicture|tabular|equation|itemize|figure|table)\*?\}")


def strip_tex(t: str) -> str:
    t = re.sub(r"%.*", "", t)
    t = re.sub(r"\\(cite|ref|eqref|label)\{[^}]*\}", " ", t)
    t = re.sub(r"\\(emph|textbf|texttt|textit)\{([^}]*)\}", r"\2", t)
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", t)
    return re.sub(r"[{}~$]", " ", t)


def sentences(block: str):
    block = re.sub(r"\s+", " ", block).strip()
    # Split on sentence enders not preceded by an abbreviation or a digit-dot-digit.
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", block):
        s = s.strip()
        if len(s.split()) >= 5:
            yield s


def scan(path: Path):
    rows = []
    depth = 0
    buf, buf_line = [], 0
    raw = path.read_text(encoding="utf-8", errors="replace").split("\n")
    for i, line in enumerate(raw, 1):
        if SKIP_ENV.search(line):
            depth += 1
        if depth == 0:
            if line.strip():
                if not buf:
                    buf_line = i
                buf.append(line)
            elif buf:
                for s in sentences(strip_tex(" ".join(buf))):
                    kinds = []
                    if NUM.search(s):
                        kinds.append("NUM")
                    if CMP.search(s):
                        kinds.append("CMP")
                    if ABS.search(s):
                        kinds.append("ABS")
                    if kinds:
                        rows.append((path.name, buf_line, "+".join(kinds), s))
                buf = []
        if END_ENV.search(line):
            depth = max(0, depth - 1)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", help="filter: NUM, CMP or ABS")
    ap.add_argument("--section", help="filter by filename prefix, e.g. 08")
    a = ap.parse_args(argv)

    files = [ROOT / "main.tex"] + sorted((ROOT / "sections").glob("*.tex"))
    rows = [r for f in files for r in scan(f)]
    if a.section:
        rows = [r for r in rows if r[0].startswith(a.section)]
    if a.kind:
        rows = [r for r in rows if a.kind in r[2]]

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["file", "line", "kind", "claim"])
        w.writerows(rows)

    per_file: dict[str, int] = {}
    per_kind: dict[str, int] = {}
    for f, _, k, _ in rows:
        per_file[f] = per_file.get(f, 0) + 1
        for part in k.split("+"):
            per_kind[part] = per_kind.get(part, 0) + 1

    print(f"{len(rows)} checkable claims\n")
    for f in sorted(per_file):
        print(f"  {f:34s} {per_file[f]:4d}")
    print()
    for k in sorted(per_kind):
        print(f"  {k}  {per_kind[k]}")
    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
