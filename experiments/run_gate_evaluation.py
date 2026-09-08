"""Apply the recommended gate and measure what gets through it.

The paper's closing rule is a two-stage procedure: exclude the known transient, then test whether
what remains is stationary, and treat a failed test as a signal not to trust the transfer-entropy
result. Section IV-H reports a correlation between a seed's stationary fraction and that seed's
false-positive rate, which is evidence that the two move together but is not the same thing as
applying the rule and measuring the outcome on each side of it.

This does the direct version. Seeds are partitioned by whether every series in that seed passes
KPSS after the transient is excluded, and the false-positive rate is computed separately for the
seeds that pass and the seeds that do not.

It reads `stationarity_vs_fpr.json`, so `run_stationarity_tests.py` and `compute_statistics.py`
must have been run first. Nothing is re-simulated here.

Writes results/gate_evaluation_summary.json.

Run with the GameBrains venv interpreter, from this directory:
    "<...>/gamebrains/.venv/Scripts/python.exe" run_gate_evaluation.py
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from provenance import write_summary

PAIRS_PER_SEED = 20        # the six-run pool used by the stationarity and window arms
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def main() -> None:
    src = OUT / "stationarity_vs_fpr.json"
    data = json.load(open(src, encoding="utf-8"))["seed_level"]

    results = {}
    for game in ("public_goods", "congestion"):
        g = data[game]
        pairs = list(zip(g["stationary_fraction"], g["late_fpr"]))
        arms = {}
        for name, keep in (("gate_passes", lambda f: f == 1.0),
                           ("gate_fails", lambda f: f < 1.0)):
            sel = [(f, r) for f, r in pairs if keep(f)]
            n_seeds = len(sel)
            n_pairs = n_seeds * PAIRS_PER_SEED
            # late_fpr is a per-seed rate over PAIRS_PER_SEED pairs, so the count is exact.
            n_sig = round(sum(r for _, r in sel) * PAIRS_PER_SEED)
            lo, hi = (proportion_confint(n_sig, n_pairs, method="wilson")
                      if n_pairs else (None, None))
            arms[name] = {"n_seeds": n_seeds, "n_significant": n_sig, "n_pairs": n_pairs,
                          "fraction": n_sig / n_pairs if n_pairs else None,
                          "wilson_95": [lo, hi]}

        a = [r for f, r in pairs if f == 1.0]
        b = [r for f, r in pairs if f < 1.0]
        u = (stats.mannwhitneyu(a, b, alternative="less") if a and b else None)
        arms["mannwhitney_pass_lower_than_fail"] = {
            "p_value": float(u.pvalue) if u else None,
            "n_pass": len(a), "n_fail": len(b),
        }
        results[game] = arms

    write_summary(OUT / "gate_evaluation_summary.json",
                  {"description": "The recommended stationarity gate applied and measured. Seeds "
                                  "are split by whether every series passes KPSS after transient "
                                  "exclusion; the false-positive rate is reported on each side.",
                   "source": src.name, "pairs_per_seed": PAIRS_PER_SEED,
                   "results": results})

    print("=== Gate applied, false-positive rate on each side ===")
    for game, arms in results.items():
        print(f"\n{game}")
        for name in ("gate_passes", "gate_fails"):
            a = arms[name]
            w = a["wilson_95"]
            print(f"   {name:12s} {a['n_seeds']:3d} seeds  "
                  f"{a['n_significant']:4d}/{a['n_pairs']:4d} = {100 * a['fraction']:5.2f}%  "
                  f"Wilson [{100 * w[0]:.1f}, {100 * w[1]:.1f}]")
        m = arms["mannwhitney_pass_lower_than_fail"]
        print(f"   Mann-Whitney, passing lower than failing: p = {m['p_value']:.3f}")
    print(f"\nWrote {OUT / 'gate_evaluation_summary.json'}")


if __name__ == "__main__":
    main()
