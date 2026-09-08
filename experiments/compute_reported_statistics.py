"""Every statistic the manuscript quotes that no other script stores.

An audit of all 53 p-values in the paper found them all arithmetically correct and eight of them
produced by nothing: they were computed once at a prompt and typed in, so a reader with the
released code could not reproduce the sentence they appear in. Correct but unreproducible is a
weaker position than the paper claims for itself, and it is the same gap that let a partial
correlation ship with the wrong degrees of freedom for months.

Each entry below names where the figure appears and recomputes it from stored counts, so nothing
here re-runs an experiment. Adding a number to the manuscript that is not produced by some script
is what this file exists to prevent; the place to add it is here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ALPHA = 0.05
N_SURROGATES = 200
# A surrogate p-value is (1 + r) / 201 with r uniform on 0..200 under the null, so rejecting at
# p < 0.05 rejects for r <= 9: ten outcomes of 201, not eleven. Writing this as
# (1 + floor(alpha * 201)) / 201 gives 11/201 = 0.0547 and is wrong; every other script in this
# directory uses 10/201, and so does the manuscript.
REALIZED_SIZE = 10 / 201


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def mcnemar(b: int, c: int) -> float:
    """Exact McNemar from the discordant counts."""
    return 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)


def titration_discordant(coupling: str, arm_a: str, arm_b: str) -> tuple[int, int]:
    """Pairs where arm_a rejects and arm_b does not, and the reverse, over every seed."""
    path = RESULTS / "effect_size_titration_pairs.jsonl"
    b = c = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pa = np.asarray(rec["p_values"][coupling][arm_a]) < ALPHA
        pb = np.asarray(rec["p_values"][coupling][arm_b]) < ALPHA
        b += int(np.sum(pa & ~pb))
        c += int(np.sum(pb & ~pa))
    return b, c


def main() -> None:
    out: dict[str, dict] = {}

    # Section IV-J and the introduction: the within-block surrogate against each of the other two
    # remedies on the public-goods titration, paired because all arms run on identical pairs.
    for arm, label in (("recommended", "exclusion"), ("conditioned", "conditioning")):
        for coupling in ("0.04", "0.08"):
            b, c = titration_discordant(coupling, "within_block", arm)
            out[f"mcnemar_within_block_vs_{label}_pgg_c{coupling}"] = {
                "quoted_in": "Section IV-J and Section I",
                "within_block_only": b, "other_only": c, "p_value": mcnemar(b, c)}

    # Section IV-G: conditioning alone overshoots below nominal in both games.
    blockwise = load("blockwise_surrogate_summary.json")["results"]
    for game in ("public_goods", "congestion"):
        cell = blockwise[game]["3_cond_whole"]
        out[f"binom_conditioning_alone_vs_size_{game}"] = {
            "quoted_in": "Section IV-G",
            "n_significant": cell["n_significant"], "n_pairs": cell["n_pairs"],
            "p_value": float(stats.binomtest(
                cell["n_significant"], cell["n_pairs"], REALIZED_SIZE).pvalue)}

    # Section IV-H: bootstrapped precision weighting against plain conditioning on the derived
    # partition. Unpaired, because only the aggregate counts of each arm were retained.
    ad = load("adaptive_blocks_summary.json")["results"]
    w, cnd = ad["adaptive_weighted"], ad["adaptive_conditional"]
    table = [[w["n_significant"], w["n_pairs"] - w["n_significant"]],
             [cnd["n_significant"], cnd["n_pairs"] - cnd["n_significant"]]]
    out["fisher_weighted_vs_conditional_derived_partition"] = {
        "quoted_in": "Section IV-H",
        "weighted": f"{w['n_significant']}/{w['n_pairs']}",
        "conditional": f"{cnd['n_significant']}/{cnd['n_pairs']}",
        "p_value": float(stats.fisher_exact(table)[1])}

    # Section IV-I: the continuous-action arm, where exclusion sits just above the test size.
    ksg = load("continuous_ksg_summary.json")["results"]
    for arm, label in (("post_transient", "exclusion"), ("full_blocked", "conditioning"),
                       ("full_within_block", "within_block")):
        cell = ksg[arm]
        out[f"binom_ksg_{label}_vs_size"] = {
            "quoted_in": "Section IV-I",
            "n_significant": cell["n_significant"], "n_pairs": cell["n_pairs"],
            "p_value": float(stats.binomtest(
                cell["n_significant"], cell["n_pairs"], REALIZED_SIZE).pvalue)}

    # Section IV-K: the partial correlation is stored as an [r, p] pair, which the p-value audit
    # cannot reach, so its p is repeated here as a scalar.
    conf = load("entropy_confound_summary.json")["correlations"]
    r_partial, p_partial = conf["partial_kpss_vs_fpr_controlling_entropy"]
    out["partial_correlation_kpss_vs_fpr_controlling_entropy"] = {
        "quoted_in": "Section IV-K", "r": float(r_partial),
        "degrees_of_freedom": load("entropy_confound_summary.json")["n_seeds"] - 3,
        "p_value": float(p_partial)}

    payload = {
        "description": "Statistics quoted in the manuscript that no experiment script stores. "
                       "Recomputed from stored counts; nothing here re-runs an experiment.",
        "alpha": ALPHA, "realized_test_size": float(REALIZED_SIZE),
        "statistics": out,
    }
    path = RESULTS / "reported_statistics_summary.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for k, v in out.items():
        print(f"  {k:52s} p = {v['p_value']:.4g}   [{v['quoted_in']}]")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
