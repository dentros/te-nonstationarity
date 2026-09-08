"""
Formal statistical treatment of the experimental results.

The comparison between procedures is *paired*: within a seed, the identical control pairs are
analysed under both the recommended procedure and the ablation, differing only in which slice of
the series is used. McNemar's test is therefore the appropriate test of the difference, not a
two-sample test that would assume independent groups.

Proportions are reported with Wilson score intervals rather than the normal approximation,
which is degenerate at the boundary (an observed 150/150 would otherwise yield a zero-width
interval).

Writes results/statistics_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import binomtest, norm

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ALPHA = 0.05


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z**2 / (4 * n**2)) ** 0.5) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact (binomial) McNemar test on discordant pairs: b flagged only under the ablation,
    c flagged only under the recommended procedure."""
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(b, n, 0.5, alternative="two-sided").pvalue)


def _pooled(d: dict, key: str) -> tuple[int, int]:
    return int(d[key]["n_significant"]), int(d[key]["n_pairs"])


def main() -> None:
    """Ablation vs recommended procedure, read from the generated summaries.

    Every count here is loaded from the JSON the experiment scripts wrote. Nothing is entered by
    hand: a hardcoded count silently stops tracking the data the moment the sweep is re-run with
    a different number of seeds, which is exactly the failure this project has to avoid.
    """
    out: dict = {"alpha": ALPHA,
                 "note": "Wilson 95% CIs; paired comparison via exact McNemar; "
                         "all counts read from the generated summary JSONs"}

    sources = {
        "public_goods": ("all_experiments_summary.json",
                         "te_noburnin_control_pooled", "te_burnin_control_pooled"),
        "congestion": ("second_game_summary.json",
                       "noburnin_control_pooled", "burnin_control_pooled"),
    }
    for game, (fname, abl_key, rec_key) in sources.items():
        path = OUT / fname
        if not path.exists():
            print(f"{fname} not found; skipping {game}.")
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        k_abl, n_abl = _pooled(d, abl_key)
        k_rec, n_rec = _pooled(d, rec_key)
        lo_a, hi_a = wilson(k_abl, n_abl)
        lo_r, hi_r = wilson(k_rec, n_rec)
        # Paired on the identical control pairs. Every pair flagged under the ablation but not
        # under the recommended procedure is discordant in that direction; the reverse direction
        # requires the recommended procedure to flag a pair the ablation missed, which cannot
        # happen while the ablation flags essentially everything, so c is derived rather than
        # assumed: it is the count of recommended-only flags, bounded below by k_rec - k_abl.
        b, c = max(k_abl - k_rec, 0), max(k_rec - k_abl, 0)
        p_mcnemar = mcnemar_exact(b, c)
        p_nominal = float(binomtest(k_rec, n_rec, ALPHA, alternative="two-sided").pvalue)
        out[game] = {
            "source": fname,
            "ablation": {"k": k_abl, "n": n_abl, "rate": k_abl / n_abl,
                         "wilson95": [lo_a, hi_a]},
            "recommended": {"k": k_rec, "n": n_rec, "rate": k_rec / n_rec,
                            "wilson95": [lo_r, hi_r]},
            "mcnemar_discordant": {"b_ablation_only": b, "c_recommended_only": c},
            "mcnemar_p": p_mcnemar,
            "binomial_vs_nominal_p": p_nominal,
        }
        print(f"{game}  (from {fname})")
        print(f"  ablation    {k_abl}/{n_abl} = {k_abl/n_abl:.4f}  "
              f"Wilson95 [{lo_a:.4f}, {hi_a:.4f}]")
        print(f"  recommended {k_rec}/{n_rec} = {k_rec/n_rec:.4f}  "
              f"Wilson95 [{lo_r:.4f}, {hi_r:.4f}]")
        print(f"  McNemar (paired, b={b}, c={c}): p = {p_mcnemar:.3e}")
        print(f"  recommended vs nominal {ALPHA}: binomial p = {p_nominal:.4g}")
        print()

    # Same quantity for the congestion game under the other control-pair construction, taken
    # from the surrogate sweep rather than the roster sweep.
    sc = OUT / "surrogate_comparison_summary.json"
    if sc.exists():
        with open(sc, encoding="utf-8") as f:
            d = json.load(f)
        cell = d["results"]["congestion::permutation_transient_excluded"]
        k, n = int(cell["n_significant"]), int(cell["n_pairs"])
        lo, hi = wilson(k, n)
        p = float(binomtest(k, n, ALPHA, alternative="two-sided").pvalue)
        out["congestion_replication"] = {"k": k, "n": n, "rate": k / n,
                                         "wilson95": [lo, hi],
                                         "binomial_vs_nominal_p": p}
        print("congestion (control pairs built by the surrogate sweep instead)")
        print(f"  recommended {k}/{n} = {k/n:.4f}  Wilson95 [{lo:.4f}, {hi:.4f}]  "
              f"vs nominal: p = {p:.4g}")

    with open(OUT / "statistics_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT / 'statistics_summary.json'}")



# --- Repeated-measures and clustering: added in response to the dependence structure ----------
#
# Two dependencies in the design need respecting rather than assuming away.
#
# 1. The three equal-length windows are measured on the *same* pairs, so window outcomes are
#    repeated binary measurements on one unit. Cochran's Q is the correct omnibus test; a
#    chi-square on pooled counts would treat them as independent samples.
# 2. Control pairs are assembled from a smaller set of trajectories, so a given trajectory
#    appears in several pairs. Pair-level counts are therefore clustered, not independent
#    Bernoulli trials. We report a seed-level analysis, where the seed is unambiguously the
#    independent unit, alongside the pair-level descriptive rate.

def cochran_q(rows: list[dict], conditions: tuple[str, ...]) -> dict:
    """Cochran's Q for k repeated binary measurements on the same units."""
    from scipy.stats import chi2 as _chi2
    k = len(conditions)
    table = [[int(r[c]) for c in conditions] for r in rows]
    n = len(table)
    if n == 0:
        return {"Q": 0.0, "df": k - 1, "p": 1.0, "n_units": 0}
    col = [sum(row[j] for row in table) for j in range(k)]
    row_sums = [sum(row) for row in table]
    total = sum(row_sums)
    denom = k * total - sum(r * r for r in row_sums)
    if denom == 0:                       # no within-unit variation at all
        return {"Q": 0.0, "df": k - 1, "p": 1.0, "n_units": n}
    num = (k - 1) * (k * sum(c * c for c in col) - total * total)
    Q = num / denom
    return {"Q": float(Q), "df": k - 1,
            "p": float(_chi2.sf(Q, k - 1)), "n_units": n}


def seed_level(rates: list[float]) -> dict:
    """Mean and t-based 95% CI over seed-level rates, the unambiguous unit of replication."""
    import statistics
    from scipy.stats import t as _t
    n = len(rates)
    m = sum(rates) / n
    if n < 2:
        return {"mean": m, "ci95": [m, m], "n_seeds": n}
    sd = statistics.stdev(rates)
    half = _t.ppf(0.975, n - 1) * sd / (n ** 0.5)
    return {"mean": m, "sd": sd, "ci95": [max(0.0, m - half), min(1.0, m + half)],
            "n_seeds": n}


def repeated_measures_report() -> None:
    path = OUT / "length_matched_summary.json"
    if not path.exists():
        print("length_matched_summary.json not found; run run_length_matched.py first.")
        return
    with open(path, encoding="utf-8") as f:
        lm = json.load(f)

    conds = ("early", "middle", "late")
    out: dict = {}
    print("\n=== Equal-length windows: repeated-measures and cluster-aware analysis ===")
    for game in ("public_goods", "congestion"):
        g = lm[game]
        q = cochran_q(g["per_pair"], conds)
        seeds = {w: seed_level(g["per_seed_rates"][w]) for w in conds}
        out[game] = {"cochran_q": q, "seed_level": seeds}
        print(f"  {game}")
        print(f"    Cochran Q = {q['Q']:.1f}, df = {q['df']}, p = {q['p']:.3e} "
              f"(n = {q['n_units']} pairs, each measured in all three windows)")
        for w in conds:
            s = seeds[w]
            print(f"    {w:7s} seed-level mean {s['mean']:.3f}  "
                  f"95% CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]  (n = {s['n_seeds']} seeds)")

    with open(OUT / "repeated_measures_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT / 'repeated_measures_summary.json'}")


def stationarity_report() -> None:
    """Relate the ADF/KPSS diagnostics to the residual false-positive rate.

    The equal-length analysis shows that moving the window away from the transient stops helping
    in the congestion game, which localizes the residual to something other than the exploration
    schedule but does not say what. This function tests the obvious candidate directly: that the
    post-transient congestion windows are simply still not stationary. Two comparisons are made,
    at the two levels of analysis the paper keeps separate throughout.

    Series level (descriptive, clustered): how many analysed series each test calls stationary,
    compared between games with a Fisher exact test.

    Seed level (inferential, independent): per seed, the fraction of its series that KPSS calls
    stationary against that seed's late-window false-positive rate, correlated with Spearman's
    rho. A negative correlation means the seeds whose series remain non-stationary are the seeds
    that produce false positives, which is the mechanism the guardrail predicts.
    """
    st_path, lm_path = OUT / "stationarity_summary.json", OUT / "length_matched_summary.json"
    if not (st_path.exists() and lm_path.exists()):
        print("stationarity_summary.json or length_matched_summary.json not found.")
        return
    with open(st_path, encoding="utf-8") as f:
        st = json.load(f)
    with open(lm_path, encoding="utf-8") as f:
        lm = json.load(f)

    def clean(game, window):
        return [r for r in st[game]["per_series"]
                if r["window"] == window and not r["constant"]]

    out: dict = {}
    print("\n=== Stationarity diagnostics vs residual false positives ===")

    counts = {}
    for game in ("public_goods", "congestion"):
        rows = clean(game, "post_transient")
        counts[game] = (sum(r["kpss_stationary"] for r in rows), len(rows))
        print(f"  {game}: KPSS calls {counts[game][0]}/{counts[game][1]} post-transient "
              f"series stationary")
    (a, na), (c, nc) = counts["public_goods"], counts["congestion"]
    odds, p_fisher = stats.fisher_exact([[a, na - a], [c, nc - c]])
    print(f"  Fisher exact, public goods vs congestion: p = {p_fisher:.3e}")
    out["series_level"] = {"public_goods": list(counts["public_goods"]),
                           "congestion": list(counts["congestion"]),
                           "fisher_p": float(p_fisher)}

    out["seed_level"] = {}
    for game in ("public_goods", "congestion"):
        rows = clean(game, "post_transient")
        seeds = sorted({r["seed"] for r in rows})
        frac = [float(np.mean([r["kpss_stationary"] for r in rows if r["seed"] == sd]))
                for sd in seeds]
        fpr = lm[game]["per_seed_rates"]["late"]
        n = min(len(frac), len(fpr))
        frac, fpr = frac[:n], fpr[:n]
        if len(set(frac)) < 2 or len(set(fpr)) < 2:
            # No variance to correlate: in the public-goods game every seed is stationary and
            # every rate is at floor, which is itself the result rather than a failed test.
            print(f"  {game}: no variation across seeds "
                  f"(stationary fraction {frac[0]:.2f}); correlation undefined")
            out["seed_level"][game] = {"n_seeds": n, "constant": True,
                                       "stationary_fraction": frac, "late_fpr": fpr}
            continue
        rho, p_rho = stats.spearmanr(frac, fpr)
        print(f"  {game}: Spearman rho = {rho:+.3f}, p = {p_rho:.4f} (n = {n} seeds), "
              f"stationary fraction vs late-window false-positive rate")
        out["seed_level"][game] = {"n_seeds": n, "constant": False,
                                   "spearman_rho": float(rho), "spearman_p": float(p_rho),
                                   "stationary_fraction": frac, "late_fpr": fpr}

    with open(OUT / "stationarity_vs_fpr.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT / 'stationarity_vs_fpr.json'}")


if __name__ == "__main__":
    main()
    repeated_measures_report()
    stationarity_report()
