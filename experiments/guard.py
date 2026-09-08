"""Regression guard. Run after every edit; any failure means revert.

A manuscript backed by 40-odd experiments has two failure modes that ordinary care does not
catch. A number can drift away from the data it came from, and a fix for one defect can silently
undo another. Separate tools cover slices of this: `verify_paper_numbers.py` traces figures to
stored results and `extract_claims.py` inventories claims. Nothing checked the interaction.

This file closes that gap. Every settled question becomes an executable assertion carrying the
evidence that settled it. Four categories:

  INTEGRITY    the LaTeX is not corrupt and the document builds
  LOCKED       facts established by measurement, which no later edit may contradict
  DERIVED      quantities recomputed from data or arithmetic, not read back from the paper
  CONSISTENCY  the paper does not contradict itself

A check never reads a number out of the manuscript and calls it verified. It recomputes from
the JSONs, from the platform source, or from arithmetic, and compares. Where the assertion is
about wording rather than value, it is written as a pattern that must or must not appear, with
the measurement that justifies it in the docstring.

    py guard.py            everything, including two pdflatex passes
    py guard.py --fast     source checks only, about two seconds
    py guard.py -v         also list the checks that pass
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
SECTIONS = ROOT / "sections"
TABLES = ROOT / "tables"
MAIN = ROOT / "main.tex"

B = chr(92)
CR, LF, TAB, FF = chr(13), chr(10), chr(9), chr(12)

_CHECKS: list["Check"] = []


@dataclass
class Check:
    ident: str
    category: str
    what: str
    fn: Callable[[], str | None]
    evidence: str = ""


def check(ident: str, category: str, what: str, evidence: str = "") -> Callable:
    """Register one assertion. The function returns None to pass, or a failure message."""
    def wrap(fn: Callable[[], str | None]) -> Callable[[], str | None]:
        _CHECKS.append(Check(ident, category, what, fn, evidence))
        return fn
    return wrap


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def tex_files() -> list[Path]:
    return sorted(SECTIONS.glob("*.tex")) + sorted(TABLES.glob("*.tex")) + [MAIN]


def tex_text() -> str:
    """All manuscript prose as one string. Comments stripped so they cannot trip a pattern."""
    out = []
    for p in tex_files():
        for line in io.open(p, encoding="utf-8").read().split(LF):
            out.append(re.sub(r"(?<!" + re.escape(B) + r")%.*", "", line))
    return LF.join(out)


def near_anchor(anchor: str, pattern: str, window: int = 300) -> bool:
    """Does `pattern` appear within `window` characters after `anchor`?

    Document-wide searches are too loose for wording assertions. "conservative" occurs in four
    unrelated places, so a check that merely finds it somewhere passed while the sentence it
    was guarding had been flattened. Assertions about a specific claim must be anchored to it.
    """
    text = re.sub(r"\s+", " ", tex_text())
    for m in re.finditer(anchor, text):
        if re.search(pattern, text[m.end():m.end() + window]):
            return True
    return False


def find(pattern: str, flags: int = 0) -> list[tuple[str, int, str]]:
    """Every (file, line, text) whose line matches, comments excluded."""
    hits = []
    rx = re.compile(pattern, flags)
    for p in tex_files():
        for i, line in enumerate(io.open(p, encoding="utf-8").read().split(LF), 1):
            bare = re.sub(r"(?<!" + re.escape(B) + r")%.*", "", line)
            if rx.search(bare):
                hits.append((p.name, i, bare.strip()))
    return hits


_json_cache: dict[str, dict] = {}


def load(name: str) -> dict:
    if name not in _json_cache:
        _json_cache[name] = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    return _json_cache[name]


def walk(node, want: str):
    """Yield every dict under `node` that has key `want`."""
    if isinstance(node, dict):
        if want in node:
            yield node
        for v in node.values():
            yield from walk(v, want)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v, want)


def cell(name: str, **match) -> dict | None:
    """Find the one result dict whose fields equal the given values."""
    for d in walk(load(name), "n_pairs"):
        if all(d.get(k) == v for k, v in match.items()):
            return d
    return None


def binom_p(k: int, n: int, p0: float) -> float:
    """Two-sided exact binomial, without SciPy so the guard has no heavy dependency."""
    def pmf(i: int) -> float:
        return math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + i * math.log(p0) + (n - i) * math.log1p(-p0))
    obs = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs * (1 + 1e-9)))


def near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


# --------------------------------------------------------------------------------------------
# INTEGRITY -- the four corruption checks HANDOFF.md describes, plus the build
# --------------------------------------------------------------------------------------------

@check("INT-01", "INTEGRITY", "no lone carriage return in any source",
       "HANDOFF.md §7: a corrupted \\ref leaves no \\ref at all, so pdflatex reports zero "
       "errors while printing 'Section efsubsec:...' into the PDF")
def _int01():
    bad = []
    for p in tex_files():
        t = io.open(p, "rb").read().decode("utf-8")
        n = sum(1 for i, c in enumerate(t) if c == CR and (i + 1 >= len(t) or t[i + 1] != LF))
        if n:
            bad.append(f"{p.name}:{n}")
    return f"lone CR in {', '.join(bad)}" if bad else None


@check("INT-02", "INTEGRITY", "no line begins with a stripped control sequence")
def _int02():
    hits = find(r"^\s*(ef|emph|times|rho|item|section|subsection)\{")
    return f"{len(hits)} stripped: {hits[:3]}" if hits else None


@check("INT-03", "INTEGRITY", "no stray tab or form feed")
def _int03():
    bad = [p.name for p in tex_files()
           if any(c in io.open(p, encoding="utf-8").read() for c in (TAB, FF))]
    return f"in {bad}" if bad else None


@check("INT-04", "INTEGRITY", "no em dashes", "user style rule, HANDOFF.md §8")
def _int04():
    hits = find(r"---")
    return f"{len(hits)} found: {hits[:3]}" if hits else None


@check("INT-10", "INTEGRITY", "the bibliography holds exactly what the manuscript cites",
       "entries outlive the sections that cited them. bibtex omits an uncited entry from the "
       "PDF, so a build never reveals it, but the .bib ships in the submission archive, where a "
       "bibliography listing work the manuscript does not cite misrepresents what it rests on")
def _int10():
    cited = set()
    for p in tex_files():
        text = re.sub(r"(?<!" + re.escape(B) + r")%.*", "", io.open(p, encoding="utf-8").read())
        for m in re.finditer(re.escape(B) + r"cite\{([^}]+)\}", text):
            cited.update(k.strip() for k in m.group(1).split(","))
    bib = set(re.findall(r"@\w+\{([^,]+),",
                         io.open(ROOT / "references.bib", encoding="utf-8").read()))
    missing = sorted(cited - bib)
    orphan = sorted(bib - cited)
    if missing:
        return f"cited but absent from references.bib: {missing}"
    if orphan:
        return f"in references.bib but cited nowhere: {orphan}"
    return None


@check("INT-08", "INTEGRITY", "no word is printed twice in a row",
       "a doubled word whose two copies sit on different source lines is invisible to a reader "
       "proofing the source and to any check that does not look across the line break, yet it "
       "prints")
def _int08():
    # "none none" is a real row of the decomposition table: conditioning none, surrogate none.
    allowed = {"none"}
    bad = []
    for p in tex_files():
        prev_last, prev_line = "", 0
        for i, line in enumerate(io.open(p, encoding="utf-8").read().split(LF), 1):
            bare = re.sub(r"(?<!" + re.escape(B) + r")%.*", "", line)
            for m in re.finditer(r"\b([A-Za-z]{2,})\s+\1\b", bare):
                if m.group(1).lower() not in allowed:
                    bad.append(f"{p.name}:{i} {m.group(0)!r}")
            words = bare.split()
            if words:
                if (prev_last and words[0].lower() == prev_last.lower()
                        and re.fullmatch(r"[A-Za-z]{2,}", words[0])
                        and words[0].lower() not in allowed):
                    bad.append(f"{p.name}:{prev_line}-{i} {prev_last!r} then {words[0]!r}")
                prev_last, prev_line = words[-1], i
    return "; ".join(bad) if bad else None


@check("CON-07", "CONSISTENCY", "every subsection of Section IV that reports a rate states its "
       "sample size", "Section IV opens by claiming this; the claim it replaced was checked "
       "and found false, 121 of 238 rates having no pair count within 260 characters")
def _con07():
    text = io.open(SECTIONS / "08_experimental_validation.tex", encoding="utf-8").read()
    parts = re.split(r"(?m)^" + re.escape(B) + r"subsection\{([^}]*)\}", text)
    size = re.compile(r"[0-9]{2,4}\s*/\s*[0-9]{2,4}|[0-9]+ (?:ordered )?pairs|[0-9]+ seeds")
    rate = re.compile(r"[0-9]+(?:\.[0-9]+)?" + re.escape(B) + "%")
    bad = [parts[i] for i in range(1, len(parts), 2)
           if rate.search(parts[i + 1]) and not size.search(parts[i + 1].replace("{,}", ""))]
    return f"reports rates without a sample size: {bad}" if bad else None


RECOMMENDATION = {
    "first move": {
        "within-block surrogate": r"(?:what we recommend|we recommend) instead changes the null"
                                  r" model|A third does not, and it is what we\s+recommend"
                                  r"|Do not begin by cutting the data",
        "transient exclusion": r"the guardrail we recommend is the exclusion"
                               r"|exclusion is what we recommend"
                               r"|begin by excluding the transient",
    },
    "most sensitive remedy": {
        "within-block surrogate": r"within-block surrogate is (?:also )?(?:measurably )?the most"
                                  r" sensitive|it is also the most sensitive|the most\s+sensitive"
                                  r" of the three\s*remedies|construction that changes least is"
                                  r" (?:also )?the most sensitive",
        "conditioning": r"[Cc]onditioning is (?:measurably )?the more sensitive",
    },
    "stationarity test": {
        "diagnostic": r"diagnostic rather than a gate|use it that way rather than as a pass"
                      r" condition",
        "gate": r"recommendation that follows, to gate the analysis",
    },
    # Added 2026-09-06. Section IV-K stated the mechanism twice, two paragraphs apart, and the
    # later statement contradicted the earlier one: an arm added after the original wording
    # showed that monotonicity is not required, and the original sentence was left saying the
    # test responds to "a deterministic trend". The introduction carried the same stale form.
    # An arm that refines a description has to retire the description it refines.
    "the mechanism": {
        "a marginal that varies with time": r"marginal that varies with time|varies with time in"
                                            r" both series|[Mm]onotonicity is not required",
        "a deterministic trend": r"responds to is therefore a deterministic trend"
                                 r"|what matters is the trend\s*in both series",
    },
}

# A claim the paper makes about the limits of its own recommendation must appear where a reader
# takes the recommendation from, not only where it was measured. On 2026-09-06 the non-monotone
# arm measured the within-block surrogate failing at 31.75%, and the conclusion's rule, which is
# the sentence a practitioner leaves with, did not mention it.
BOUNDARY_MUST_APPEAR = {
    "10_conclusion.tex": (r"31\.8|31\.75|near-constant inside it|moves appreciably\s*within a"
                          r" block",
                          "the block-length condition the non-monotone arm measured"),
}


# A limitation is a claim about what the paper did not do, and it decays: the arm that closes
# it lands, the section reporting the arm is written, and the sentence saying it was never done
# survives somewhere else. That happened twice on 2026-09-03/04, both times caught by grep
# rather than by any check. Each entry pairs the result file whose existence closes a gap with
# the wording that may no longer be said once it does.
CLOSED_GAPS = {
    "multivariate_te_summary.json": (
        r"multivariate conditioning (?:and non-uniform embedding )?(?:are|is) ?untested"
        r"|so multivariate conditioning\s*and non-uniform embedding",
        "conditioning on other agents' series is measured and leaves the rate at 100%"),
    "within_run_control_summary.json": (
        r"[Ww]e did not run it|until someone does, the calibration evidence",
        "the within-run null control exists and is reported in Section IV-D"),
    "estimator_floor_summary.json": (
        r"measurably conservative",
        "the floor measurement attributes the shortfall to the estimator"),
    "blockcount_sweep_summary.json": (
        r"we have not established what\s*fraction|no plateau",
        "the block-count sweep establishes the plateau and the derived partition"),
}


# Where each stored result lands in the paper, or why it does not. Maintained by hand, which is
# the point: an experiment that ran and went unreported is invisible to every other check here,
# because the numbers that are in the paper stay consistent and nobody notices the ones that
# never arrived. The mutual-information arm sat unreported for weeks while the title claimed the
# breadth it establishes, and no check could have caught it.
#
# Three automated designs were tried and all three failed, which is why this is a ledger and not
# an inference. Matching percentages passed a manuscript with the arm deleted, since 100.00%
# occurs in many arms. Demanding the fraction form raised six false alarms, since arms are often
# reported as a bare rate. Restricting to marks owned by one file leaves the MI arm with no marks
# at all, because run_schedule_manipulation produces the identical 400/400 and 9/400. Two
# different experiments can yield the same numbers, so no numeric rule can tell them apart.
#
# What the check below computes is therefore weaker and honest: every file under results/ is
# named here. Adding an experiment means adding its line, and writing that line is the moment
# someone decides where it belongs.
REPORTING_LEDGER = {
    "all_experiments_summary.json": "Section IV-B, minus the withdrawn eight-run pooled rates",
    "second_game_summary.json": "Section IV-C, Table II",
    "length_matched_summary.json": "Section IV-C, Table III",
    "surrogate_comparison_summary.json": "Section IV-E, Table IV",
    "blockwise_surrogate_summary.json": "Section IV-F, Table V, the four-way decomposition",
    "conditional_te_summary.json": "Section IV-F, Table VI, the block sweep",
    "blockcount_sweep_summary.json": "Section IV-F, the plateau and the derived partition",
    "adaptive_titration_summary.json": "Section IV-H, the derived partition at 2,000 pairs and "
                                       "its titration against the fixed count",
    "reported_statistics_summary.json": "no section of its own; it holds the statistics the "
                                        "manuscript quotes that no experiment script stores, so "
                                        "every p-value in the paper has a producing script",
    "multivariate_te_summary.json": "Section IV-F, conditioning on other agents' series",
    "adaptive_blocks_summary.json": "Section IV-F, the KPSS-derived partition and the weighting arm",
    "epsilon_binning_summary.json": "Section IV-F, where the partition puts its resolution",
    "continuous_ksg_summary.json": "Section IV-F, continuous actions and a kNN estimator",
    "conditional_sensitivity_summary.json": "Section IV-F, 60 of 60 on the real roster",
    "conditional_congestion_summary.json": "Section IV-F, the remedy in the second game",
    "schedule_manipulation_summary.json": "Section IV-G, staggered and constant exploration",
    "within_run_control_summary.json": "Section IV-D, the null control inside one run",
    "ensemble_te_summary.json": "Section IV-H, estimating across runs",
    "detrend_baseline_summary.json": "Section IV-I, differencing and re-thresholding",
    "effect_size_titration_summary.json": "Section IV-J, Table VIII, the four-arm titration",
    "titration_congestion_summary.json": "Section IV-J, the same titration in the coordination "
                                         "game, which is the game the recommendation exists for",
    "synthetic_drift_summary.json": "Section IV-K, trend against entropy level",
    "nonmonotone_drift_summary.json": "Section IV-K, whether the failure needs a monotone "
                                      "trend, and where the block remedy stops working",
    "estimator_floor_summary.json": "Section IV-B, the floor at the post-transient marginal",
    "stationarity_summary.json": "Section IV-L, ADF and KPSS diagnostics",
    "entropy_confound_summary.json": "Section IV-L, entropy against stationarity as competing "
                                     "predictors of the residual, r = +0.59 and r = -0.32",
    "kpss_calibration_summary.json": "Section IV-L, the simulated KPSS null for binary series",
    "gate_threshold_summary.json": "Section IV-L, all six settings of the gate",
    "seed_level_tests_summary.json": "Sections IV-A and IV-L, the clustered pair-level tests "
                                     "recomputed with the seed as the independent unit",
    "cutoff_sensitivity_summary.json": "Section IV-C, the 800-round cutoff error",
    "mi_guardrail_summary.json": "Section IV-K, mutual information on the same null control",
    "case_study_summary.json": "Section IV-M, entropy and MI on the same system",
    "statistics_summary.json": "Section IV-B, the paired tests behind the main contrast",
    "repeated_measures_summary.json": "Section IV-C, the seed-level analysis",
    # Ran, deliberately not in the manuscript.
    "pool_gap_summary.json": "NOT REPORTED: the eight-run pool was withdrawn, so this diagnoses "
                             "a gap that no longer exists; kept as supplementary provenance",
    "blockwise_surrogate_summary_10seed.json": "NOT REPORTED: superseded by the 100-seed run, "
                                               "kept so the change in the numbers is auditable",
    "continuous_ksg_summary_3arm.json": "NOT REPORTED: the continuous arm before the "
                                        "within-block surrogate was added to it, kept so the "
                                        "three published figures remain traceable",
    "episode_hypothesis_summary.json": "NOT REPORTED: a refuted explanation for the congestion "
                                       "residual; the paper reports the one it kept",
    "magnitude_threshold_summary.json": "NOT REPORTED: an alternative that neither helped nor is "
                                        "claimed; supplement only",
    "decomposition_floor_summary.json": "NOT REPORTED: the floor for the decomposition cells "
                                        "changed no claim, unlike the post-transient floor",
    "gate_evaluation_summary.json": "NOT REPORTED: superseded by the six-setting enumeration",
    "stationarity_vs_fpr.json": "NOT REPORTED: the per-seed source the gate enumeration uses",
    "surrogate_comparison_partial.json": "NOT REPORTED: a working artefact from an interrupted "
                                         "run, superseded by surrogate_comparison_summary.json",
}


@check("CON-12", "CONSISTENCY", "no arm is called an independent replication of another",
       "on 2026-09-06 the paper claimed three congestion estimates came from 'independently "
       "generated stream sets with different generator seeds' and that two public-goods sweeps "
       "'differ only in seed count'. Both false. Every arm builds its runs from the same "
       "expression at the same seeds, so they share trajectories; what differs is pair "
       "selection, surrogate draw or estimator implementation. Agreement between them is "
       "weaker evidence than replication and must not be written as replication")
def _con12():
    # Every stream builder in the experiments derives its run seeds from one of two
    # expressions, so any two arms at overlapping seed ranges share trajectories. That is a
    # property of the code, not of the prose, and it is read from the code here.
    exprs = {"public goods": r"seed \* 100 \+ 10 \* k",
             "congestion": r"seed \* 1000 \+ k"}
    users: dict[str, list[str]] = {k: [] for k in exprs}
    for p in sorted(HERE.glob("run_*.py")):
        src = p.read_text(encoding="utf-8")
        for game, rx in exprs.items():
            if re.search(rx, src):
                users[game].append(p.name)
    shared = {g: v for g, v in users.items() if len(v) > 1}
    if not shared:
        return None                       # nothing shares a builder; the claim would be fine

    text = re.sub(r"\s+", " ", tex_text())
    banned = {
        r"independently\s*generated stream": "the arms share trajectories by construction",
        r"differ (?:from the first )?only in seed count":
            "they differ in estimator implementation as well",
        r"an independent replication of the rates": "same trajectories, same pairs",
        r"reproduces the calibration result on independently generated streams":
            "same builder, same seeds",
    }
    bad = [f"{pat} ({why})" for pat, why in banned.items() if re.search(pat, text)]
    return "; ".join(bad) if bad else None


@check("CON-11", "CONSISTENCY", "every stored result is named in the reporting ledger",
       "this does NOT verify that an arm is reported, only that someone decided where it goes. "
       "Three numeric designs were tried and all three failed, the last because two different "
       "experiments produce the identical 400/400 and 9/400, so no rule over numbers can tell "
       "them apart. The ledger is maintained by hand and the check enforces its completeness, "
       "which is the part a machine can do")
def _con11():
    have = {p.name for p in RESULTS.glob("*.json") if "checkpoint" not in p.name}
    missing = sorted(have - set(REPORTING_LEDGER))
    stale = sorted(set(REPORTING_LEDGER) - have)
    bad = []
    if missing:
        bad.append(f"ran but not in the ledger, so nobody has said where they go: {missing}")
    if stale:
        bad.append(f"in the ledger but no longer under results/: {stale}")
    return "; ".join(bad) if bad else None


@check("CON-10", "CONSISTENCY", "no limitation outlives the experiment that closed it",
       "a stale caveat is worse than a missing one: it tells a reviewer the paper did not do "
       "something it did do, and invites the objection the arm was run to answer. Twice on "
       "2026-09-03/04 a section kept its caveat after the closing arm landed, and no invariant "
       "tracked it because the guard checks values and wordings, not whether a gap is still a gap")
def _con10():
    bad = []
    for result, (pattern, why) in CLOSED_GAPS.items():
        if not (RESULTS / result).exists():
            continue                      # the gap is genuinely open; the caveat belongs
        hits = find(pattern)
        if hits:
            bad.append(f"{result} closes this but {hits[0][0]}:{hits[0][1]} still says otherwise "
                       f"({why})")
    return "; ".join(bad) if bad else None


@check("CON-09", "CONSISTENCY", "no two sections recommend different things",
       "on 2026-09-03 the conclusion said 'do not begin by cutting the data' while the abstract "
       "and introduction still framed transient exclusion as the guardrail; the discussion called "
       "conditioning the most sensitive remedy after the titration had measured the within-block "
       "surrogate above it; and the conclusion contradicted itself on both. Numbers were "
       "consistent throughout, which is why nothing caught it: CON-02 checks values against data "
       "and no check compared claims against each other")
def _con09():
    text = re.sub(r"\s+", " ", tex_text())
    bad = []
    for slot, options in RECOMMENDATION.items():
        found = {name for name, pat in options.items() if re.search(pat, text)}
        if len(found) > 1:
            bad.append(f"{slot}: the paper says both {sorted(found)}")
        if not found:
            bad.append(f"{slot}: no section states it any more, so the claim was reworded away")

    # Absence of conflict is not agreement. Today's failure was a conclusion that changed the
    # recommendation while the abstract and introduction kept the old one, and a check that only
    # looked for contradictory phrasings would have passed a conclusion that simply stopped
    # saying anything. The first move must be stated in all three places a reader takes it from.
    pat = RECOMMENDATION["first move"]["within-block surrogate"]
    for name in _SUMMARY_FILES:
        p = next((q for q in tex_files() if q.name == name), None)
        if p is None:
            continue
        body = re.sub(r"\s+", " ", re.sub(r"(?<!" + re.escape(B) + r")%.*", "",
                                          io.open(p, encoding="utf-8").read()))
        if not re.search(pat, body):
            bad.append(f"{name} no longer states the recommended first move")

    # A measured limit of the recommendation must reach the reader who takes the recommendation.
    for name, (pattern, what) in BOUNDARY_MUST_APPEAR.items():
        p = next((q for q in tex_files() if q.name == name), None)
        if p is None:
            continue
        body = re.sub(r"\s+", " ", re.sub(r"(?<!" + re.escape(B) + r")%.*", "",
                                          io.open(p, encoding="utf-8").read()))
        if not re.search(pattern, body):
            bad.append(f"{name} does not state {what}")
    return "; ".join(bad) if bad else None


@check("CON-08", "CONSISTENCY", "the submission documents carry the manuscript's current title",
       "neither is compiled with the paper, so both drift silently: on 2026-09-02 the cover "
       "letter named a title two versions old, and on 2026-09-03 the Zenodo metadata named the "
       "one before last. Either would have reached an editor or a DOI record")
def _con08():
    m = re.search(re.escape(B) + r"title\{(.+?)\}", io.open(MAIN, encoding="utf-8").read(),
                  re.S)
    if not m:
        return "main.tex has no title to compare against"
    words = re.sub(r"\s+", " ", m.group(1)).strip()
    bad = []
    for name in ("cover_letter_ieee_access.md", "ZENODO.md"):
        p = ROOT / name
        if not p.exists():
            continue                      # a document that does not exist yet is not a defect
        if words not in re.sub(r"\s+", " ", io.open(p, encoding="utf-8").read()):
            bad.append(name)
    return f"{bad} do not contain the current title: {words!r}" if bad else None


@check("CON-06", "CONSISTENCY", "the title does not promise a count the body does not keep",
       "the paper measures eight interventions; naming three in the title made every reader "
       "count for themselves and reach a different number. Scoped to the title on purpose: the "
       "body may count what it has just enumerated, and a document-wide ban fired on the "
       "conclusion's 'the three remedies at matched size', where the three are named two "
       "sentences earlier")
def _con06():
    m = re.search(re.escape(B) + r"title\{(.+?)\}",
                  io.open(MAIN, encoding="utf-8").read(), re.S)
    if not m:
        return "main.tex has no title"
    if re.search(r"\b(two|three|four|five|six|seven|eight|\d+)\s+remedies\b", m.group(1), re.I):
        return f"the title promises a count: {re.sub(chr(10), ' ', m.group(1))!r}"
    return None


@check("INT-05", "INTEGRITY", "abstract at most 250 words",
       "IEEE Access submission form. The abstract sits within a word or two of the cap, so any "
       "sentence added there can put the submission over: qualifying the derived-partition claim "
       "took it to 252 on this counter and it was trimmed back. This check is the only one that "
       "covers the cap, and a second one was added and removed on 2026-09-07 by someone who did "
       "not know it existed; look here before writing another")
def _int05():
    s = io.open(MAIN, encoding="utf-8").read()
    a = s[s.index(B + "begin{abstract}"):s.index(B + "end{abstract}")]
    # Count what the reader sees, which is what a submission form counts. Escaped percent and
    # the tie stay attached to their number, so "$100\%$" is one word and not three.
    a = a.replace(B + "%", "%").replace("~", "")
    # re.escape is required here: a bare backslash before "[" makes the class an escaped
    # bracket, so the pattern matches nothing at all and every command name is counted.
    a = re.sub(re.escape(B) + r"[a-zA-Z]+\*?", " ", a)
    for ch in "{}$" + B:
        a = a.replace(ch, "")
    n = len(a.split())
    return f"{n} words" if n > 250 else None


@check("INT-07", "INTEGRITY", "the bibliography is intact and every citation resolves",
       "running bibtex before the first pdflatex pass empties main.bbl silently: the build "
       "still reports 22 pages and zero errors while shipping 72 unresolved citations, and the "
       "packages were once rebuilt in that state")
def _int07():
    bbl = ROOT / "main.bbl"
    if not bbl.exists():
        return "main.bbl is missing; run pdflatex, bibtex, pdflatex, pdflatex"
    n = bbl.read_text(encoding="utf-8", errors="replace").count(B + "bibitem")
    if n < 40:
        return f"main.bbl holds {n} entries; it was emptied by a bibtex run out of order"
    cited = set()
    for m in re.finditer(re.escape(B) + r"cite\{([^}]+)\}", tex_text()):
        cited.update(k.strip() for k in m.group(1).split(","))
    keys = set(re.findall(re.escape(B) + r"bibitem\{([^}]+)\}", bbl.read_text(encoding="utf-8")))
    missing = sorted(cited - keys)
    return f"cited but absent from main.bbl: {missing}" if missing else None


@check("INT-06", "INTEGRITY", "document builds clean and the PDF has no broken refs",
       "slow: two pdflatex passes; skipped under --fast")
def _int06():
    bbl = ROOT / "main.bbl"
    if bbl.exists():
        (ROOT / "guardchk.bbl").write_bytes(bbl.read_bytes())
    # A pass takes about two seconds. Anything beyond a minute is a stuck toolchain, most often
    # MiKTeX waiting on a package prompt or a lock on the output file, and a guard meant to run
    # after every edit must never hang.
    try:
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-jobname=guardchk",
                            "main.tex"], cwd=ROOT, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        for f in ROOT.glob("guardchk.*"):
            f.unlink(missing_ok=True)
        return "pdflatex did not finish within 60 s; check for a lock or a package prompt"
    log = ROOT / "guardchk.log"
    if not log.exists():
        return "pdflatex produced no log"
    text = log.read_text(encoding="utf-8", errors="replace")
    problems = []
    if text.count(LF + "!"):
        problems.append(f"{text.count(LF + '!')} errors")
    if re.search(r"(Reference|Citation).*undefined", text):
        problems.append("undefined references")
    if "Overfull" in text:
        problems.append(f"{text.count('Overfull')} overfull boxes")

    pdf = ROOT / "guardchk.pdf"
    if pdf.exists():
        try:
            txt = subprocess.run(["pdftotext", "-q", str(pdf), "-"], capture_output=True,
                                 text=True, errors="replace", timeout=60).stdout
            n = len(re.findall(r"\bef(?:subsec|sec|tab|fig|eq)\b", txt))
            if n:
                problems.append(f"{n} broken refs visible in the PDF")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass                                  # pdftotext is optional; absence is not a defect
    for f in ROOT.glob("guardchk.*"):
        f.unlink()
    return "; ".join(problems) if problems else None


# --------------------------------------------------------------------------------------------
# DERIVED -- recomputed from data or arithmetic, never read back from the paper
# --------------------------------------------------------------------------------------------

@check("DER-01", "DERIVED", "epsilon reaches its floor at round 7823",
       "ceil(ln(0.02)/ln(0.9995)) = ceil(7822.09) = 7823; eps(7822)=0.020001 > 0.02")
def _der01():
    t = math.ceil(math.log(0.02) / math.log(0.9995))
    while 0.9995 ** t > 0.02:
        t += 1
    if t != 7823:
        return f"arithmetic gives {t}"
    if find(r"7\{,\}822"):
        return "the paper still says 7,822"
    return None if find(r"7\{,\}823") else "the paper states neither 7,823 nor 7,822"


@check("DER-02", "DERIVED", "realized test size with 200 surrogates is 10/201",
       "p = (1+m)/(S+1) rejects when m <= floor(alpha*(S+1))-1 = 9, so size = 10/201 = 0.0498")
def _der02():
    size = (math.floor(0.05 * 201) - 1 + 1) / 201
    if not near(size, 10 / 201, 1e-12):
        return f"derivation gives {size}"
    return None if find(r"10/201") else "the paper does not state the realized size"


@check("DER-03", "DERIVED", "the shortfall below the test size is attributed to the estimator",
       "this check has now asserted three different things, and the sequence is the point. On "
       "the eight-run pool 126/3000 = 4.20% gave p = 0.053, so 'conservative' was forbidden. On "
       "the six-run pool 61/2000 = 3.05% gives p = 3e-5, so it was required. Then the floor was "
       "measured: stationary independent series with the same marginals give 53/2000 = 2.65%, "
       "indistinguishable from the observed rate (Fisher p = 0.51), so the shortfall is the "
       "estimator at p = 0.010 and the word is wrong again. Only the last of the three rests on "
       "a measurement of what the estimator does when the null is true by construction")
def _der03():
    c = load("length_matched_summary.json")["public_goods"]["late"]
    k, n = c["n_significant"], c["n_pairs"]
    try:
        fl = load("estimator_floor_summary.json")
    except FileNotFoundError:
        return "the estimator floor is missing; the attribution of the shortfall is unsupported"
    f = fl["floor"]
    if (fl["observed_post_transient"]["n_significant"], fl["observed_post_transient"]["n_pairs"]) \
            != (k, n):
        return f"the floor was measured against {fl['observed_post_transient']}, not {k}/{n}"
    # Attribution to the estimator holds only while the two are indistinguishable.
    if fl["observed_vs_floor_fisher_p"] < 0.05:
        return (f"the observed rate now separates from the floor "
                f"(p = {fl['observed_vs_floor_fisher_p']:.3g}); the attribution must be redone")
    if find(r"measurably\s+conservative"):
        return "'measurably conservative' has returned; the floor says the estimator did that"
    if not near_anchor(r"flags 61 of", r"floor the estimator", window=1400):
        return "the main passage no longer attributes the shortfall to the estimator"
    return None


@check("DER-04", "DERIVED", "the late window's shortfall is stated and attributed, not flattened",
       "61/2000 against 0.0498 gives p = 3e-5, which is real and must not be smoothed away; a "
       "blanket edit flattened it on 2026-08-29 and it had to be restored. What changed on "
       "2026-09-03 is the attribution, not the number: the estimator's floor at this marginal is "
       "2.65% and the observed rate does not separate from it, so the sentence must report the "
       "shortfall and point at the estimator rather than call the window conservative")
def _der04():
    d = load("length_matched_summary.json")
    c = d["public_goods"]["late"] if "late" in d.get("public_goods", {}) else None
    k, n = (c["n_significant"], c["n_pairs"]) if c else (None, None)
    if (k, n) != (61, 2000):
        return f"data now gives {k}/{n}, not 61/2000"
    p = binom_p(k, n, 10 / 201)
    if p >= 0.05:
        return f"p = {p:.5f}, the claim would no longer hold"
    if not near_anchor(r"furthest window", r"below the\s+realized size", window=200):
        return "the late-window sentence no longer states the shortfall"
    if not near_anchor(r"furthest window", r"estimator at this marginal", window=500):
        return "the shortfall is stated but no longer attributed to the estimator"
    return None


@check("DER-05", "DERIVED", "Miller-Madow offset is quantised, not a noise floor",
       "(m_X + m_Y - m_XY - 1)/(2N ln2) takes only 0 or -1.443e-4 at N=5000 on this data")
def _der05():
    off = (1 + 1 - 3) / (2 * 5000 * math.log(2))
    if not near(off, -1.443e-4, 1e-7):
        return f"arithmetic gives {off:.4e}"
    return None if find(r"1\.443") else "the paper no longer states the quantised offset"


@check("DER-06", "DERIVED", "the KPSS gate's 3-of-100 pass rate is arithmetic",
       "per-series pass 341/600 = 0.5683, and 0.5683^6 = 3.4%, matching the observed 3 seeds")
def _der06():
    s = load("stationarity_summary.json")["congestion"]["summary"]["post_transient"]
    frac = s["kpss_fails_to_reject_stationarity"] / s["n_series"]
    if not near(frac, 341 / 600, 1e-9):
        return f"KPSS now gives {s['kpss_fails_to_reject_stationarity']}/{s['n_series']}"
    return None if near(frac ** 6 * 100, 3.4, 0.1) else f"p^6 now {frac ** 6 * 100:.2f}%"


@check("DER-07", "DERIVED", "Phi and autonomy rest on 99 seeds, not 100",
       "seed 97 fails with 'emd: LP solve failed (HiGHS Infeasible)'; every other field is present")
def _der07():
    d = load("all_experiments_summary.json")
    n = d["phi_best_genome"]["n"]
    if n != 99:
        return f"summary now reports n = {n}"
    recs = [r["phi_autonomy_best_genome"] for r in d["per_seed"]]
    missing = [i for i, r in enumerate(recs) if "phi" not in r]
    if missing != [97]:
        return f"seeds without Phi are now {missing}"
    # The subsection reporting these was cut on 2026-09-01, so the manuscript no longer
    # states an n. If it is ever restored, it must say 99 and not 100.
    # Naming Phi as out of scope is not reporting it. Only a printed value needs the n.
    if find(re.escape(B) + r"Phi\s*=\s*\$?[0-9]"):
        return None if find(r"99 that completed|One of the 100 is missing") else \
            "a Phi value is reported again but the missing seed is not disclosed"
    return None


# --------------------------------------------------------------------------------------------
# LOCKED -- measured facts that no later edit may contradict
# --------------------------------------------------------------------------------------------

@check("LCK-01", "LOCKED", "the animat arm is 5,000 rounds with no burn-in",
       "case_study.run_markovbrain_experiment(rounds=5000); MI uses the whole record while "
       "the Q-learning MI uses ql_tail")
def _lck01():
    src = (HERE / "case_study.py").read_text(encoding="utf-8")
    if "rounds: int = 5000" not in src:
        return "case_study.py no longer defaults to 5000 rounds"
    if "mutual_information_per_agent(mb_records)" not in \
            (HERE / "run_all_experiments.py").read_text(encoding="utf-8"):
        return "the animat MI no longer runs on the full record"
    return None if find(r"5\{,\}000\$?-round") else \
        "the paper no longer states the 5,000-round sample for the noise floor"


@check("LCK-02", "LOCKED", "the positive control's 1,400 pairs have degenerate surrogates",
       "surrogate_std_bits is 0.0 in all 1,400; TE is exactly zero in only 1,124 of them, so "
       "the mechanism is the collapsed null, not a zero statistic")
def _lck02():
    ps = load("all_experiments_summary.json")["per_seed"]
    const = [v for r in ps for k, v in r["te_burnin_real_by_pair"].items()
             if v["surrogate_std_bits"] == 0.0]
    if len(const) != 1400:
        return f"{len(const)} degenerate pairs, expected 1400"
    if any(v["p_value"] != 1.0 for v in const):
        return "not every degenerate pair returns p = 1.0"
    # The word may appear; a specificity *value* may not, because these pairs cannot be
    # flagged under any estimator and scoring them as correct rejections measures the roster.
    quoted = find(r"specificity (?:is|of|was)?\s*\$?[0-9]|0/1\{,\}400")
    return f"a specificity value has reappeared: {quoted[:2]}" if quoted else None


@check("LCK-03", "LOCKED", "block conditioning recovers 60/60 and flags 0/140",
       "conditional_sensitivity_summary.json, identical at 1, 8 and 32 blocks")
def _lck03():
    res = load("conditional_sensitivity_summary.json")
    got = {k: (v.get("connected_recovered"), v.get("unconnected_flagged"))
           for k, v in res.get("results", res).items() if isinstance(v, dict)}
    bad = {k: v for k, v in got.items() if v != (60, 0)}
    return f"block counts disagreeing: {bad}" if bad else None


@check("LCK-04", "LOCKED", "MI and TE agree at 9/400 by coincidence, not duplication",
       "both run on the same 400 pairs; the flagged sets overlap in exactly 1 pair")
def _lck04():
    # Both files hold a full-series cell at 400/400 as well; the post-transient one is meant.
    mi = next((v for k, v in load("mi_guardrail_summary.json").get("results", {}).items()
               if k == "post"), None)
    tab = next((v for k, v in load("schedule_manipulation_summary.json").get("results", {}).items()
                if k == "tabular::shared::post"), None)
    if mi is None or tab is None:
        return "one of the two post-transient 400-pair cells is missing"
    if mi["n_significant"] != 9 or tab["n_significant"] != 9:
        return f"MI {mi['n_significant']}/400 and TE {tab['n_significant']}/400"
    return None if find(r"coincidence rather than duplication") else \
        "the paper no longer explains the identical counts"


@check("LCK-05", "LOCKED", "every agent sees an identical public observation",
       "public_goods.py: next_obs = [k] * self.n_agents, so no agent observes another's action")
def _lck05():
    src = Path(ROOT.parents[1] / "gametheoretic platform" / "gamebrains" /
               "games" / "public_goods.py")
    if not src.exists():
        return None                      # platform not reachable; not a manuscript defect
    if "next_obs = [k] * self.n_agents" not in src.read_text(encoding="utf-8"):
        return "the observation is no longer identical across agents"
    return None


@check("LCK-06", "LOCKED", "defection is strictly dominant by cost*(1-mpcr)",
       "payoff = mpcr*k*cost - cost*[cooperate]; the gap is 0.25 at every level for mpcr=0.75")
def _lck06():
    gap = {round(0.75 * o - (0.75 * (o + 1) - 1.0), 10) for o in range(5)}
    return None if gap == {0.25} else f"dominance gap is no longer constant: {gap}"


@check("LCK-07", "LOCKED", "no estimator dispatches work across threads",
       "determinism given a seed does not imply thread independence; both are separately true")
def _lck07():
    rx = re.compile(r"\b(workers\s*=|n_jobs|ThreadPool|ProcessPool|multiprocessing|Parallel\()")
    hits = [p.name for p in HERE.glob("run_*.py") if rx.search(p.read_text(encoding="utf-8"))]
    return f"threading appeared in {hits}" if hits else None


@check("LCK-09", "LOCKED", "the weighted-vs-conditioned ordering is not claimed",
       "9.0% against 6.5% on the same 200 pairs, Fisher p = 0.46. The paper's own standard, "
       "that 200 pairs cannot separate 6% from 5%, applies here too")
def _lck09():
    d = load("adaptive_blocks_summary.json").get("results", {})
    w = d.get("adaptive_weighted", {}).get("n_significant")
    c = d.get("adaptive_conditional", {}).get("n_significant")
    if (w, c) != (18, 13):
        return f"data now gives weighted {w}, conditioned {c}, not 18 and 13"
    # The disclaimer itself contains the words, so match only the asserted form: the phrase
    # must not be preceded by a negation within the same clause.
    flat = re.sub(r"\s+", " ", tex_text())
    asserted = [m.group(0) for m in re.finditer(
        r"[^.]{0,120}?[WwDd]\w*eighting[^.]{0,80}?"
        r"(?:is worse|performs worse|is weaker than)[^.]{0,40}", flat)
        if not re.search(r"not claim|do not|does not|rather than", m.group(0))]
    return f"an unestablished ordering is asserted: {asserted[:1]}" if asserted else None


@check("LCK-10", "LOCKED", "the titration threshold is attributed to exclusion, not to both",
       "at c = 0.04 exclusion detects 48.5% and conditioning 58.0%, so only exclusion has "
       "fallen below one half there")
def _lck10():
    rows = load("effect_size_titration_summary.json").get("results", {})
    r = rows.get("0.04") or rows.get(0.04)
    if r:
        exc = r.get("recommended", {}).get("fraction")
        con = r.get("conditioned", {}).get("fraction")
        if exc is not None and con is not None and not (exc < 0.5 <= con):
            return f"data changed: exclusion {exc}, conditioning {con}"
    bad = find(r"either remedy falls below one half|"
               r"[Dd]etection falls below one half at \$c")
    return f"the threshold is still attributed to both: {bad[:1]}" if bad else None


@check("LCK-11", "LOCKED", "conditioning is not claimed to fix the coordination game",
       "run on congestion it reaches 8.5% on the full series and 9.5% post-transient, both "
       "above the size of the test, where the same partition reaches 6.0% and nominal in the "
       "social dilemma. The remedy was measured only on the game that did not need it until "
       "this arm was added")
def _lck11():
    try:
        d = load("conditional_congestion_summary.json")["results"]
    except FileNotFoundError:
        return "the congestion conditioning arm is missing; the remedy is untested where needed"
    full = d["full_series"]["32"]["fraction"]
    post = d["post_transient"]["32"]["fraction"]
    if full <= 10 / 201 or post <= 10 / 201:
        return f"data changed: full {full:.3f}, post {post:.3f} now at or below nominal"
    return None if find(r"does not transfer to the game that needed it") else \
        "the paper no longer states that conditioning fails on the coordination game"


@check("LCK-12", "LOCKED", "the ensemble estimator is calibrated in both games",
       "3.3% and 6.7% on the untrimmed series where the pooled statistic gives 100% and 99.3%. "
       "On 30 tests the congestion interval is [1.8%, 21.3%], which contains what exclusion and "
       "conditioning already achieve, so no improvement may be claimed from it")
def _lck12():
    try:
        r = load("ensemble_te_summary.json")["results"]
    except FileNotFoundError:
        return "the ensemble arm is missing; Section V names it as the candidate"
    for game in ("public_goods", "congestion"):
        e = r[game]["ensemble"]
        p = r[game]["pooled"]
        if e["fraction"] > 0.15:
            return f"{game} ensemble rate is now {e['fraction']:.3f}, no longer near nominal"
        if p["fraction"] < 0.9:
            return f"{game} pooled rate is now {p['fraction']:.3f}; the contrast has gone"
    if not find(r"Estimating Across Runs Instead of Over Time"):
        return "the paper no longer reports the ensemble arm"
    bad = find(r"coordination residual addressed|calibrated in both\s*games on the untrimmed")
    return f"the ensemble is claimed beyond its 30 tests: {bad[:1]}" if bad else None


@check("LCK-13", "LOCKED", "no calibration figure rests on the collided eight-run pool",
       "the eight-run pool derives run seeds as s+100+10k, which collides across seeds and "
       "leaves 170 distinct trajectories behind 800 (seed, stream) cells, so its 100 seed-level "
       "rates are not 100 replications; the six-run pool uses 100s+10k and collides for none. "
       "The pool gap this once explained no longer exists: the main 2x2 is measured on the "
       "six-run pool throughout, so there are no longer two estimates to reconcile")
def _lck13():
    eight = {s + 100 + 10 * k for s in range(100) for k in range(8)}
    six = {100 * s + 10 * k for s in range(100) for k in range(6)}
    if len(eight) != 170 or len(six) != 600:
        return f"seed maps changed: eight-run {len(eight)}, six-run {len(six)}"
    if not find(r"only 170\s*$|170\s*\n?distinct trajectories|drew on 170"):
        return "the paper no longer records why the eight-run pool was withdrawn"
    revived = find(r"126 of\s*$|126\s+of\s+3|4\.20" + re.escape(B) + "%")
    return f"the withdrawn eight-run calibration figure has returned: {revived[:1]}" \
        if revived else None


@check("DER-12", "DERIVED", "the cross-implementation claim in the contributions still holds",
       "the contributions promise that the headline values are re-derived by an independently "
       "written implementation and cross-checked against a third-party toolkit. "
       "independent_verification.py is that promise, and it was never run by this guard, so the "
       "claim rested on someone having run it once. It covers entropy, mutual information and the "
       "bivariate transfer entropy against pyinform; DER-09 covers the conditional routine, which "
       "it does not reach")
def _der12():
    script = HERE / "independent_verification.py"
    if not script.exists():
        return "independent_verification.py is missing; the contributions claim it exists"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=180, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "independent_verification.py did not finish"
    out = r.stdout or r.stderr
    if r.returncode != 0:
        lines = [ln.strip() for ln in out.splitlines() if "MISMATCH" in ln or "FAIL" in ln]
        return "; ".join(lines[:3]) or "the independent implementation disagrees"
    if "pyinform not installed" in out:
        return ("pyinform is absent, so the third-party cross-check the contributions promise "
                "did not run; install it or withdraw the claim")
    return None


@check("DER-13", "DERIVED", "the recomputed statistics file is current, not stale",
       "reported_statistics_summary.json holds the statistics the manuscript quotes that no "
       "experiment produces, and DER-10 checks the paper's p-values against it. That is circular "
       "if the file is stale: an experiment could be re-run, its counts change, and the quoted "
       "p-values keep matching a file computed from the old counts. This regenerates it and fails "
       "if anything moved, which makes the chain from data to quoted p-value unbroken")
def _der13():
    script = HERE / "compute_reported_statistics.py"
    target = HERE / "results" / "reported_statistics_summary.json"
    if not script.exists():
        return "compute_reported_statistics.py is missing"
    before = target.read_text(encoding="utf-8") if target.exists() else None
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=120, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "compute_reported_statistics.py did not finish"
    if r.returncode != 0:
        return f"compute_reported_statistics.py failed: {(r.stderr or r.stdout).strip()[-200:]}"
    after = target.read_text(encoding="utf-8") if target.exists() else None
    if before is not None and before != after:
        return ("the stored statistics were stale: regenerating them changed the file, so a "
                "p-value in the manuscript may have been checked against an outdated value")
    return None


@check("CON-16", "CONSISTENCY", "no file that ships narrates this project's own history",
       "the supplementary archive carries every experiment script, so their docstrings are read "
       "by whoever opens the supplement. Several described how this manuscript came to be rather "
       "than what the code does, and one characterised the work in terms a submission should not "
       "volunteer about itself. A rationale should give the technical reason a check exists, "
       "which serves the reader better anyway. The trigger list lives in check_disclosure.py so "
       "that naming it here does not make this string trip it. HANDOFF.md and COVERAGE.md are "
       "exempt: they hold exactly this material and build_packages.py keeps them out of every "
       "archive")
def _con16():
    script = HERE / "check_disclosure.py"
    if not script.exists():
        return "check_disclosure.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "check_disclosure.py did not finish"
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stdout or r.stderr).splitlines() if ".py:" in ln]
        return "; ".join(lines[:3]) or "a shipping file narrates the project's history"
    return None


@check("CON-15", "CONSISTENCY", "the arXiv metadata is the manuscript's, not an earlier revision's",
       "CON-08 checks that the submission documents carry the current title, and the title is the "
       "part that changes least. The abstract is the part that changes most, and it is pasted into "
       "arXiv by hand from ARXIV_METADATA.txt. On 2026-09-08 that file held an abstract from an "
       "earlier revision, quoting a titration result of 82.5% against 48.5% that the paper no "
       "longer reports, and 26 pages for a 28-page document. Uploading the package replaces the "
       "source and leaves the listing's abstract alone, so that text would have gone live "
       "unnoticed. Regenerate with sync_arxiv_metadata.py --write")
def _con15():
    script = HERE / "sync_arxiv_metadata.py"
    if not script.exists():
        return "sync_arxiv_metadata.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "sync_arxiv_metadata.py did not finish"
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stdout or r.stderr).splitlines()
                 if ln.strip().startswith("the ") or "page counts" in ln]
        return "; ".join(lines[:3]) or "ARXIV_METADATA.txt does not match the manuscript"
    return None


@check("MAP-01", "CONSISTENCY", "every check appears in the coverage map and every class has a status",
       "COVERAGE.md turns 'have we found everything?', which nobody can answer, into 'does every "
       "enumerated class have a status?', which is finite. That only works while the map is "
       "complete, and a map maintained by good intentions falls behind: INT-13 was written to "
       "catch an over-length abstract that INT-05 had been catching since August, because there "
       "was no map to read. This check makes the map a precondition for adding a check. Every "
       "status must be COVERED, CONTROLLED or ACCEPTED, so a row cannot be left blank or vague")
def _map01():
    path = ROOT / "COVERAGE.md"
    if not path.exists():
        return "COVERAGE.md is missing; without it there is no stopping rule"
    text = path.read_text(encoding="utf-8", errors="replace")

    ids = sorted({m.group(1) for m in re.finditer(
        r'@check\("([A-Z]{3}-[0-9]{2})"', (HERE / "guard.py").read_text(encoding="utf-8"))})
    unmapped = [i for i in ids if i not in text]
    if unmapped:
        return (f"checks absent from COVERAGE.md, so nobody has said what class they cover: "
                f"{unmapped}")

    rows = re.findall(r"^\|\s*([A-F][0-9])\s*\|([^|]*)\|\s*([A-Z]+)\s*\|", text, re.M)
    if len(rows) < 20:
        return f"the coverage map lists only {len(rows)} classes; it had 22"
    allowed = {"COVERED", "CONTROLLED", "ACCEPTED"}
    bad = [(r[0], r[2]) for r in rows if r[2] not in allowed]
    if bad:
        return f"classes with a status outside {sorted(allowed)}: {bad}"
    return None


@check("DER-11", "DERIVED", "every figure in the manuscript traces to stored data or is named",
       "verify_paper_numbers.py has existed since 2026-08 and was a report: it printed a list "
       "nobody was obliged to act on, and 13 figures sat on that list for weeks. It is now a "
       "gate. Anything it cannot trace must appear in its ACCEPTED_UNTRACED list with the reason "
       "it is not a result, so a new untraced figure means a number entered the manuscript "
       "without a source. One entry stands today: '22 of 100' is a count of seeds, not a rate")
def _der11():
    script = HERE / "verify_paper_numbers.py"
    if not script.exists():
        return "verify_paper_numbers.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=120, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "verify_paper_numbers.py did not finish"
    if r.returncode != 0:
        out = (r.stdout or r.stderr).splitlines()
        try:
            start = next(i for i, ln in enumerate(out) if "UNEXPECTED" in ln)
            detail = "; ".join(ln.strip() for ln in out[start + 1:start + 4])
        except StopIteration:
            detail = (out[-1].strip() if out else "no output")
        return f"a figure traces to nothing and is not on the accepted list: {detail}"
    return None


@check("DER-10", "DERIVED", "every p-value in the manuscript is one of the stored p-values",
       "53 p-values are quoted and each was verified once by hand, which found them all correct "
       "and eight of them stored nowhere. This makes that permanent. A quote is accepted when a "
       "stored value lies within half a unit of the last significant figure it commits to, which "
       "is the rounding the author applied; relative tolerance is the wrong test and rejected "
       "eight correct values. Per-seed arrays are excluded from the pool: with them it holds "
       "2,436 values, dense enough that anything matches, and the check becomes a rubber stamp. "
       "What it does NOT verify is that a p belongs to the sentence it sits in")
def _der10():
    script = HERE / "check_pvalues.py"
    if not script.exists():
        return "check_pvalues.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "check_pvalues.py did not finish"
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stdout or r.stderr).splitlines() if ".tex:" in ln]
        return "; ".join(lines[:3]) or "a quoted p-value matches no stored value"
    return None


@check("CON-14", "CONSISTENCY", "every result the paper reports has a script that produces it",
       "the Data Availability statement says the analysis code is released, which is false for a "
       "result computed at a prompt. entropy_confound_summary.json was exactly that: its own "
       "provenance recorded script = -c, no released file named it, and reproducing it is what "
       "exposed a partial correlation carrying the wrong degrees of freedom. A file the ledger "
       "marks NOT REPORTED is exempt, since an archived copy has no producing script by design")
def _con14():
    scripts = {p.name: p.read_text(encoding="utf-8", errors="replace")
               for p in HERE.glob("*.py") if p.name != "guard.py"}
    orphans = []
    for name, disposition in REPORTING_LEDGER.items():
        if disposition.startswith("NOT REPORTED"):
            continue
        if not any(name in text for text in scripts.values()):
            orphans.append(name)
    if orphans:
        return ("reported but produced by no released script, so the release cannot reproduce "
                f"them: {sorted(orphans)}")
    return None


@check("INT-12", "INTEGRITY", "every package carries everything the manuscript needs",
       "the three zips are built from an explicit manifest, so a section or figure added to the "
       "paper does not reach them until the manifest is edited too. That failure is silent at "
       "build time and loud at the publisher. This walks the source for every input, include and "
       "includegraphics and checks each package carries it, allowing the arXiv package's flat "
       "layout. It does not check that the packages are current: rebuild them after editing")
def _int12():
    script = HERE / "check_packages.py"
    if not script.exists():
        return "check_packages.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "check_packages.py did not finish"
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stdout or r.stderr).splitlines()
                 if "missing" in ln or "does not exist" in ln]
        return "; ".join(lines[:3]) or "a package is incomplete"
    return None


@check("CON-13", "CONSISTENCY", "no summarizing section states a percentage Section IV does not",
       "the abstract, introduction, discussion and conclusion report results rather than produce "
       "them, so every percentage in them must appear in Section IV where the measurement and its "
       "sample size are given. This is the general form of the failure that started this round of "
       "work, where the abstract said 3.0% and the introduction 4.2% for what a reader took to be "
       "one quantity. It caught three roundings that had drifted apart: 6.36% written 6.4%, "
       "93.83% written 93.8%, and 31.75% written 31.8%. Trailing zeros count as the same figure; "
       "nothing else does")
def _con13():
    script = HERE / "check_summary_sections.py"
    if not script.exists():
        return "check_summary_sections.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "check_summary_sections.py did not finish"
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stdout or r.stderr).splitlines()
                 if "appears in no form" in ln or "could not locate" in ln]
        return "; ".join(lines[:4]) or "a summarizing section states a figure Section IV does not"
    return None


@check("INT-11", "INTEGRITY", "a count and the percentage written beside it agree",
       "the manuscript states the same rate twice in one breath, as '61/2,000 = 3.05%' or '4 of "
       "40, 10.0%', and an edit that moves one without the other leaves a sentence that "
       "contradicts itself in its own words. This is arithmetic over the text alone, so it holds "
       "whatever the experiments say and needs no stored result. The pairing is deliberately "
       "narrow: an earlier version allowed 80 characters of prose between the count and the "
       "percentage and raised 10 false alarms in 27 pairs, pairing a gate threshold of '5 of 6' "
       "with the rate in the next column")
def _int11():
    script = HERE / "check_arithmetic.py"
    if not script.exists():
        return "check_arithmetic.py is missing"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=60, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "check_arithmetic.py did not finish"
    if r.returncode != 0:
        lines = [ln.strip() for ln in (r.stdout or r.stderr).splitlines() if ln.strip()]
        detail = "; ".join(lines[1:4]) if len(lines) > 1 else "no detail"
        return f"a count and its percentage disagree: {detail}"
    return None


@check("DER-09", "DERIVED", "the routine behind the recommendation is verified, not just used",
       "independent_verification.py covers entropy, mutual information and the bivariate transfer "
       "entropy, all computed by the platform. It does not cover _conditional_te, which is a "
       "separate implementation written for this paper and is what actually computes the "
       "within-block headline, the conditioning arm, the titration and every block sweep. "
       "verify_conditional_te.py closes that gap: at constant Z the routine must reduce exactly to "
       "the platform's _te_bits and to the independently written one, both already cross-checked "
       "against pyinform; at non-constant Z it must agree with a second joint encoding; and it "
       "must return the source entropy on a deterministic copy and the estimator floor when the "
       "conditioning variable d-separates the pair")
def _der09():
    script = HERE / "verify_conditional_te.py"
    if not script.exists():
        return "verify_conditional_te.py is missing; the recommendation rests on an unverified routine"
    try:
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                           timeout=180, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return "verify_conditional_te.py did not finish"
    if r.returncode != 0:
        tail = (r.stdout or r.stderr).strip().splitlines()
        detail = tail[-1] if tail else "no output"
        return f"verify_conditional_te.py failed: {detail}"
    return None


@check("LCK-17", "LOCKED", "the within-run control is a null by construction and still fails",
       "the agent anneals on the training schedule and discards every observation, so influence "
       "into it is a property of the code rather than an assumption about the game. The ablation "
       "flags 100% of drifter-to-drifter and 93.8% of learner-to-drifter pairs; both remedies "
       "return to the size of the test. The reverse direction is not a null and must never be "
       "scored as error: a drifter's action enters the signal the learners read")
def _lck17():
    try:
        r = load("within_run_control_summary.json")["results"]
    except FileNotFoundError:
        return "the within-run control is missing; the cross-run limitation is then unaddressed"
    if r["drifter_to_learner"]["null_by_construction"]:
        return "the reverse direction is marked as a null; it is not one and must not be scored"
    for g in ("drifter_to_drifter", "learner_to_drifter"):
        if not r[g]["null_by_construction"]:
            return f"{g} is no longer marked null by construction"
        if r[g]["ablation"]["fraction"] < 0.9:
            return (f"{g}: the ablation is now {r[g]['ablation']['fraction']:.3f}, so the "
                    f"within-run failure this arm exists to show is gone")
        for arm in ("excluded", "within_block"):
            p = r[g][arm]["binom_p_vs_realized_size"]
            if p < 0.05:
                return (f"{g}/{arm} now separates from the test size (p = {p:.3g}), so the claim "
                        f"that both remedies control it within a run no longer holds")
    return None


@check("LCK-16", "LOCKED", "the trend causes the failure, not the entropy level",
       "Section IV-K reports entropy and stationarity confounded at r = -0.45 and cannot "
       "separate them observationally. Synthetic Bernoulli series can: the drifting arm and the "
       "constant arm share a pooled marginal distribution exactly, so their marginal entropy is "
       "identical by construction, and they give 100% against 5.80%. A third arm with lower "
       "entropy and no trend gives 5.15%. The paper may claim the mechanism only while both "
       "constant arms remain at the size of the test and the drifting one does not")
def _lck16():
    try:
        r = load("synthetic_drift_summary.json")["results"]
    except FileNotFoundError:
        return "the synthetic manipulation is missing; the mechanism claim is then an assertion"
    if r["drift"]["fraction"] < 0.9:
        return f"the drifting arm is now {r['drift']['fraction']:.4f}, so the contrast is gone"
    for arm in ("const_marginal", "const_low_entropy"):
        p = r[arm]["binom_p_vs_realized_size"]
        if p < 0.05:
            return (f"{arm} is now distinguishable from the test size (p = {p:.3g}), so removing "
                    f"the trend no longer restores calibration")
    if r["anti_drift"]["fraction"] < 0.9:
        return ("opposing trends no longer fail, so the mechanism does depend on the sign and "
                "the sentence about agreement in sign is wrong")
    # The whole argument rests on the two arms sharing a marginal, which is a property of the
    # schedule rather than of the run. If that stops holding, the comparison is not entropy-matched.
    s = load("synthetic_drift_summary.json")["schedule"]
    if not near(s["pooled_mean"], 0.0998, 5e-4):
        return f"the pooled mean is now {s['pooled_mean']:.4f}; the arms are no longer matched"
    return None


@check("LCK-15", "LOCKED", "the stationarity gate's operating point sits between 5 and 4 of 6",
       "the gate has six settings and all six are reported, so the boundary is enumerated "
       "rather than selected: at five of six, 22 seeds and 440 pairs give 6.36% and p = 0.19 "
       "against the realized size; at four of six, 9.50% and p = 4e-9. The paper may claim the "
       "boundary only while the data still puts it there")
def _lck15():
    try:
        rows = load("gate_threshold_summary.json")["results"]["congestion"]["settings"]
    except FileNotFoundError:
        return "the gate enumeration is missing; Table tab:gate is then unsupported"
    by_k = {r["min_stationary_series"]: r for r in rows}
    if len(by_k) != 6:
        return f"the gate no longer has six settings: {sorted(by_k)}"
    five, four = by_k[5]["pass"], by_k[4]["pass"]
    if five["binom_p_vs_realized_size"] < 0.05:
        return (f"five of six now gives p = {five['binom_p_vs_realized_size']:.3g}, so it is "
                f"distinguishable from the test size and the operating point claim fails")
    if four["binom_p_vs_realized_size"] >= 0.05 or four["fraction"] <= 10 / 201:
        return "four of six is no longer above the test size, so the boundary is elsewhere"
    # The whole re-analysis is void unless the loosest setting reproduces the published total.
    loosest = by_k[1]["pass"]
    if (loosest["n_significant"], loosest["n_pairs"]) != (236, 2000):
        return f"the loosest gate gives {loosest['n_significant']}/{loosest['n_pairs']}, not 236/2000"
    if not near_anchor(r"Table~" + re.escape(B) + r"ref\{tab:gate\} locates the boundary",
                       r"not distinguishable from the size of the test", window=400):
        return "the passing arm is no longer stated as indistinguishable rather than equal"
    return None


@check("LCK-14", "LOCKED", "the within-block surrogate alone is a remedy in both games",
       "at 100 seeds and 2,000 pairs per game it gives 5.25% and 5.50%, both indistinguishable "
       "from the realized test size, while the conditioning combination gives 5.05% and 8.55% "
       "and misses in the coordination game. The 10-seed sweep read 2.0% and 4.5%, which was a "
       "low draw: the claim survived the tenfold increase but the numbers did not, so the "
       "assertion is tied to the calibration claim rather than to a point estimate")
def _lck14():
    try:
        r = load("blockwise_surrogate_summary.json")["results"]
    except FileNotFoundError:
        return "the decomposition arm is missing; the IV-D generalisation is then unsupported"
    size = 10 / 201
    for game in ("public_goods", "congestion"):
        d = r[game]["2_uncond_blockwise"]
        p = binom_p(d["n_significant"], d["n_pairs"], size)
        if p < 0.05:
            return (f"{game}: the surrogate-only cell is {d['fraction']:.4f}, no longer "
                    f"indistinguishable from the test size (p = {p:.3g})")
    d = r["congestion"]["4_cond_blockwise"]
    if binom_p(d["n_significant"], d["n_pairs"], size) >= 0.05:
        return ("the conditioning combination now reaches nominal in the coordination game, so "
                "the reason for preferring the surrogate change there is gone")
    bad = find(r"any construction that works by\s*breaking the correspondence")
    return f"the refuted generalisation has returned: {bad[:1]}" if bad else None


@check("LCK-08", "LOCKED", "re-binarised detrending is the identity map",
       "for binary x and a local mean strictly inside (0,1), sign(x-m) = x; measured 0 of "
       "12,000 samples changed")
def _lck08():
    return None if find(r"identity map|changes \$0\$ of") else \
        "the paper no longer states that re-thresholding changes nothing"


# --------------------------------------------------------------------------------------------
# CONSISTENCY -- the paper must not contradict itself
# --------------------------------------------------------------------------------------------

@check("CON-01", "CONSISTENCY", "known-bad strings have not returned",
       "a denylist, not an invariant: it catches only what has already been found wrong once, "
       "and its passing says nothing about wording nobody has checked yet")
def _con01():
    banned = {
        r"29\.7" + B + B + "%": "the real-roster rate is 29.6% (0.2965)",
        r"0\.882 " + B + B + r"pm 0\.067": "stale; the JSON gives 0.8803 +/- 0.1625",
        r"0/1" + B + r"{," + B + r"}400":
            "removed: those pairs cannot be flagged under any estimator",
        r"[Oo]nly the amount of remaining transient varies":
            "marginal entropy also varies, 0.752 to 0.083 bits",
        r"for every series in every condition":
            "ADF gives 562 of 600 on the post-transient congestion window",
        r"slightly conservative, on this null control":
            "vague where the data is not: 61/2000 against the realized size gives p = 3e-5, "
            "which is 'measurably conservative'; 'slightly' understates it and dates from the "
            "withdrawn eight-run pool, where the rate was 4.20% and no direction was supportable",
        r"restores nominal calibration":
            "200 pairs cannot separate 6% from 5%",
        r"leaves both the series and the estimand untouched":
            "conditioning estimates T(Y->X|Z), which is also a different estimand",
    }
    bad = [f"{pat} ({why})" for pat, why in banned.items() if find(pat)]
    return "; ".join(bad) if bad else None


_SUMMARY_FILES = ("main.tex", "01_introduction.tex", "10_conclusion.tex")


def summary_spans() -> list[tuple[str, str, list[int]]]:
    """(file, flattened prose, char -> line) for the abstract, introduction and conclusion.

    Section IV legitimately reports one quantity under several designs and says which is which,
    so a document-wide numeric comparison there is meaningless. The three summary sections are
    different: a number in them is the paper speaking in its own voice about its own result.
    Restricting the registry to those three is what lets a capture pattern be narrow enough to
    be worth having. A window-based version of this check was tried first and reported 26
    values for one quantity, all but one of them noise.
    """
    out = []
    for p in tex_files():
        if p.name not in _SUMMARY_FILES:
            continue
        flat, idx = "", []
        for i, line in enumerate(io.open(p, encoding="utf-8").read().split(LF), 1):
            bare = re.sub(r"(?<!" + re.escape(B) + r")%.*", "", line)
            bare = bare.replace(B + "%", "%").replace("$", "").replace("{,}", "")
            bare = bare.strip() + " "
            flat += bare
            idx += [i] * len(bare)
        out.append((p.name, flat, idx))
    return out


def captures(pattern: str, groups: tuple[int, ...]) -> list[tuple[str, str]]:
    """(number exactly as written, "file:line") per match, taking the first group that fired."""
    hits = []
    rx = re.compile(pattern)
    for name, flat, idx in summary_spans():
        for m in rx.finditer(flat):
            raw = next((m.group(g) for g in groups if m.group(g)), None)
            if raw is not None:
                hits.append((raw, name + ":" + str(idx[m.start()])))
    return hits


def _pct(d: dict) -> float:
    return 100.0 * d["n_significant"] / d["n_pairs"]


def _lm(game: str) -> float:
    """Post-transient rate, six-run pool, 20 pairs, 100 seeds. Rounds 8,000 to 12,000."""
    return _pct(load("length_matched_summary.json")[game]["late"])


def _bw(game: str, cell: str) -> float:
    """A cell of the four-way decomposition, full untrimmed series, six-run pool."""
    return _pct(load("blockwise_surrogate_summary.json")["results"][game][cell])


def _stationary(game: str) -> float:
    """Percent of the 600 post-transient series KPSS does not call non-stationary."""
    d = load("stationarity_summary.json")[game]["summary"]["post_transient"]
    n = d["kpss_fails_to_reject_stationarity"]
    if n > 600:
        raise ValueError(f"{game}: {n} exceeds the 600 series measured")
    return 100.0 * n / 600


def _positive_control() -> tuple[int, int]:
    """593 of 600, recomputed from the raw per-pair p-values rather than read back.

    Connected means both endpoints respond to the public signal, which is Q0, Q1 and TFT;
    AllC and AllD hold a constant strategy, so their 14 pairs admit no specificity figure.
    """
    connected = ("0->1", "0->4", "1->0", "1->4", "4->0", "4->1")
    hits = total = 0
    for s in load("all_experiments_summary.json")["per_seed"]:
        for k in connected:
            total += 1
            if s["te_burnin_real_by_pair"][k]["p_value"] < 0.05:
                hits += 1
    return hits, total


# Each entry: the sentence pattern that must capture the number, which groups may carry it,
# and the value recomputed from data. Binding to data rather than to the text is deliberate:
# two locations that agree with each other and disagree with the JSON is exactly the failure a
# text-against-text comparison cannot see.
HEADLINE: dict[str, tuple[str, tuple[int, ...], Callable[[], float]]] = {
    "exclusion rate, social dilemma": (
        r"(?:reaches|brings the rate to|brought the rate to) ([0-9.]+)% in the social dilemma",
        (1,), lambda: _lm("public_goods")),
    "exclusion rate, coordination game": (
        r"but ([0-9.]+)% in the coordination game"
        r"|coordination game it stall\w+ (?:near|at) ([0-9.]+)%",
        (1, 2), lambda: _lm("congestion")),
    "ablation rate, social dilemma": (
        r"rates? (?:of|to) ([0-9.]+)% and [0-9.]+%", (1,),
        lambda: _bw("public_goods", "1_uncond_whole")),
    "ablation rate, coordination game": (
        r"rates? (?:of|to) [0-9.]+% and ([0-9.]+)%", (1,),
        lambda: _bw("congestion", "1_uncond_whole")),
    "within-block surrogate, social dilemma": (
        r"within blocks of training time[^.]{0,200}?reaches ([0-9.]+)% and [0-9.]+%", (1,),
        lambda: _bw("public_goods", "2_uncond_blockwise")),
    "within-block surrogate, coordination game": (
        r"within blocks of training time[^.]{0,200}?reaches [0-9.]+% and ([0-9.]+)%", (1,),
        lambda: _bw("congestion", "2_uncond_blockwise")),
    "stationary fraction, social dilemma": (
        r"([0-9.]+)% of (?:the )?social-dilemma series", (1,),
        lambda: _stationary("public_goods")),
    "stationary fraction, coordination game": (
        r"(?:against |but )only ([0-9.]+)% of (?:the )?coordination", (1,),
        lambda: _stationary("congestion")),
    "positive control, recovered": (
        r"recovers ([0-9]+) of (?:the )?[0-9]+", (1,),
        lambda: float(_positive_control()[0])),
    "positive control, connected": (
        r"recovers [0-9]+ of (?:the )?([0-9]+)", (1,),
        lambda: float(_positive_control()[1])),
}


@check("CON-02", "CONSISTENCY",
       "every headline number in the abstract, introduction and conclusion equals its data",
       "an invariant for the registered quantities only: its passing means those numbers agree "
       "with the JSONs, and says nothing about any quantity not in HEADLINE")
def _con02():
    bad = []
    for name, (pattern, groups, expect) in HEADLINE.items():
        try:
            want = expect()
        except (KeyError, ValueError, FileNotFoundError) as exc:
            bad.append(f"{name}: data source unavailable ({exc!r})")
            continue
        got = captures(pattern, groups)
        if not got:
            bad.append(f"{name}: pattern captured nothing, so the sentence it guarded was "
                       f"reworded and is now unguarded")
            continue
        for raw, where in got:
            dec = len(raw.split(".")[1]) if "." in raw else 0
            if f"{want:.{dec}f}" != f"{float(raw):.{dec}f}":
                bad.append(f"{name}: text says {raw}, data gives {want:.4g} ({where})")
    return "; ".join(bad) if bad else None


@check("CON-03", "CONSISTENCY", "every \\ref points at a label that exists")
def _con03():
    text = tex_text()
    labels = set(re.findall(re.escape(B) + r"label\{([^}]+)\}", text))
    refs = set(re.findall(re.escape(B) + r"(?:eq)?ref\{([^}]+)\}", text))
    missing = sorted(refs - labels)
    return f"dangling: {missing}" if missing else None


@check("CON-04", "CONSISTENCY", "the reporting checklist has six items and says so")
def _con04():
    n = len(set(re.findall(r"\(R([1-9])\)", tex_text())))
    if n != 6:
        return f"{n} distinct R-items found, expected 6"
    if find(r"these five items|states five reporting"):
        return "the text still says five"
    return None


# --------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--fast", action="store_true", help="skip the pdflatex build check")
    ap.add_argument("-v", "--verbose", action="store_true", help="also list passing checks")
    a = ap.parse_args(argv)

    order = ["INTEGRITY", "DERIVED", "LOCKED", "CONSISTENCY"]
    failed: list[tuple[Check, str]] = []
    passed = skipped = 0

    for cat in order:
        rows = [c for c in _CHECKS if c.category == cat]
        head = False
        for c in rows:
            if a.fast and c.ident == "INT-06":
                skipped += 1
                continue
            try:
                bad = c.fn()
            except Exception as exc:                      # a check that cannot run is a failure
                bad = f"check raised {type(exc).__name__}: {exc}"
            if bad:
                failed.append((c, bad))
            else:
                passed += 1
            if bad or a.verbose:
                if not head:
                    print(f"\n{cat}")
                    head = True
                mark = "FAIL" if bad else "ok  "
                print(f"  [{mark}] {c.ident}  {c.what}")
                if bad:
                    print(f"         -> {bad}")
                    if c.evidence:
                        print(f"         evidence: {c.evidence}")

    print(f"\n{'-' * 78}")
    tail = f", {skipped} skipped" if skipped else ""
    if failed:
        print(f"GUARD FAILED: {len(failed)} of {passed + len(failed)} checks{tail}")
        print("Revert with: git checkout -- <file>, or fix and re-run.")
        return 1
    print(f"guard passed: {passed} checks{tail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
