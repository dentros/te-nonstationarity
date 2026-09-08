"""Where does the stationarity gate stop working? A complete enumeration of its settings.

Section IV-K applies the gate as a conjunction: a seed passes only if *every* one of its six
series passes KPSS. In the coordination game that admits 3 seeds of 100, so the arm that
measures the paper's own final recommendation rests on 60 pairs, and the paper says so. That is
honest but weak, and the weakness is in the threshold rather than in the rule.

With six series per seed the gate has exactly six settings, "at least k of 6 stationary" for
k = 1..6. There is no continuous parameter to search over, so sweeping all six is a complete
enumeration and not a threshold hunt; that distinction is what makes the result reportable.

Nothing is simulated. Both inputs already exist per seed in stationarity_vs_fpr.json: the
fraction of that seed's series KPSS calls stationary after the transient is excluded, and that
seed's late-window false-positive rate on the null control. Reconstruction is exact, and the
check that it is exact is that the k = 1 row, which admits every seed, reproduces the published
236/2000 and 61/2000 of the late window.

Writes results/gate_threshold_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st
from statsmodels.stats.proportion import proportion_confint

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from provenance import stamp

SRC = _HERE / "results" / "stationarity_vs_fpr.json"
OUT = _HERE / "results" / "gate_threshold_summary.json"
N_SERIES = 6           # series per seed, so the gate has six settings and no more
PAIRS_PER_SEED = 20
REALIZED_SIZE = 10 / 201
GAMES = ("public_goods", "congestion")

# The published late-window totals. If the reconstruction below does not reproduce these, the
# per-seed rates are not the ones the paper reports and nothing here may be used.
EXPECTED_TOTAL = {"public_goods": (61, 2000), "congestion": (236, 2000)}


def sweep(stationary_fraction: np.ndarray, late_fpr: np.ndarray) -> list[dict]:
    """One row per gate setting, from strictest to loosest."""
    k_stationary = np.rint(stationary_fraction * N_SERIES).astype(int)
    rows = []
    for k in range(N_SERIES, 0, -1):
        passes = k_stationary >= k
        n_pass = int(passes.sum())
        if n_pass == 0:
            continue
        hit_pass = int(round(float(late_fpr[passes].sum()) * PAIRS_PER_SEED))
        n_pairs_pass = n_pass * PAIRS_PER_SEED
        hit_fail = int(round(float(late_fpr[~passes].sum()) * PAIRS_PER_SEED))
        n_pairs_fail = (len(late_fpr) - n_pass) * PAIRS_PER_SEED

        lo, hi = proportion_confint(hit_pass, n_pairs_pass, method="wilson")
        p = st.binomtest(hit_pass, n_pairs_pass, REALIZED_SIZE).pvalue
        rows.append({
            "min_stationary_series": k,
            "n_seeds_passing": n_pass,
            "pass": {"n_significant": hit_pass, "n_pairs": n_pairs_pass,
                     "fraction": hit_pass / n_pairs_pass,
                     "wilson_95": [lo, hi], "binom_p_vs_realized_size": p,
                     "verdict": ("at nominal" if p >= 0.05
                                 else "below nominal" if hit_pass / n_pairs_pass < REALIZED_SIZE
                                 else "above nominal")},
            "fail": ({"n_significant": hit_fail, "n_pairs": n_pairs_fail,
                      "fraction": hit_fail / n_pairs_fail} if n_pairs_fail else None),
        })
    return rows


def main() -> None:
    seed_level = json.loads(SRC.read_text(encoding="utf-8"))["seed_level"]
    results = {}

    for game in GAMES:
        d = seed_level[game]
        sf = np.asarray(d["stationary_fraction"], dtype=float)
        fp = np.asarray(d["late_fpr"], dtype=float)
        rows = sweep(sf, fp)

        loosest = rows[-1]
        got = (loosest["pass"]["n_significant"], loosest["pass"]["n_pairs"])
        if got != EXPECTED_TOTAL[game]:
            raise SystemExit(f"{game}: the loosest gate gives {got[0]}/{got[1]}, not "
                             f"{EXPECTED_TOTAL[game][0]}/{EXPECTED_TOTAL[game][1]}; the per-seed "
                             f"rates are not the published ones and this sweep is void")
        results[game] = {"n_seeds": len(sf), "settings": rows}

    payload = {
        "description": "Every setting of the stationarity gate, 'at least k of 6 series "
                       "stationary'. Re-analysis of stored per-seed quantities; nothing is "
                       "simulated. Six series per seed means six settings, so this is a "
                       "complete enumeration rather than a threshold search.",
        "provenance": stamp(), "source": SRC.name, "n_series_per_seed": N_SERIES,
        "pairs_per_seed": PAIRS_PER_SEED, "realized_test_size": REALIZED_SIZE,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for game in GAMES:
        print(f"\n=== {game} ===")
        print(f"  {'gate':16s} {'seeds':>5s}  {'passing seeds':>22s}  {'95% CI':>16s}"
              f"  {'p':>9s}  {'verdict':<14s} {'failing seeds':>16s}")
        for r in results[game]["settings"]:
            p_ = r["pass"]
            f_ = r["fail"]
            ci = f"[{100 * p_['wilson_95'][0]:.2f}, {100 * p_['wilson_95'][1]:.2f}]%"
            fail = (f"{f_['n_significant']:4d}/{f_['n_pairs']:<5d}={100 * f_['fraction']:5.2f}%"
                    if f_ else "        --      ")
            print(f"  >={r['min_stationary_series']} of 6 series {r['n_seeds_passing']:5d}  "
                  f"{p_['n_significant']:5d}/{p_['n_pairs']:<6d} = {100 * p_['fraction']:6.2f}%"
                  f"  {ci:>16s}  {p_['binom_p_vs_realized_size']:9.3g}  "
                  f"{p_['verdict']:<14s} {fail}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
