"""Calibrate KPSS on binary series, and test whether stationarity explains the pool gap.

Two loose ends, both about the same test.

**Calibration.** The paper applies KPSS to binary action series using the asymptotic critical
values statsmodels supplies, and says so, restricting itself to comparing counts between games
rather than reading them as exact type-I rates. But two later uses do read them absolutely: the
recursive partition stops when a segment passes, and the gate admits a seed when every series
passes. Both need a calibrated threshold. Without one the 3-of-100 pass rate could be mostly a
miscalibrated test rather than genuine non-stationarity, and the geometric pass-rate problem
cannot be reasoned about, since that argument needs the per-series false-rejection rate.

The fix is a simulated null. Generate binary series that are stationary by construction, with
the length and the success probability of the real ones, take the empirical distribution of the
KPSS statistic, and read the false-rejection rate off it at the nominal threshold.

**The pool gap.** The two null-control pools give 4.20% and 3.05% for the same quantity, a
difference the paper flags at p = 0.022 and does not explain, having ruled out clustering. The
paper's own diagnosis supplies a hypothesis it never tested: pools differ in how many of their
runs remain non-stationary after the transient is excluded. If the eight-run pool carries more
non-stationary series, the higher rate follows from the paper's central finding rather than
being an anomaly beside it.

Writes results/kpss_calibration_summary.json.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import kpss

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GB = _HERE.parents[2] / "gametheoretic platform"
if str(_GB) not in sys.path:
    sys.path.insert(0, str(_GB))

from gamebrains.agents.classic import AllD
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.public_goods import PublicGoodsGame

from provenance import stamp

N_SIM = 2000                # simulated stationary series per cell
WINDOW = 4000               # length of the post-transient window the paper tests
ALPHA = 0.05
EIGHT_RUN_SEEDS = list(range(40))    # enough to separate pass rates, not to estimate one finely
ROUNDS = 12000
BURN_IN = 8000
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _kpss_stat(x: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # p outside the interpolation table is expected
        return float(kpss(x.astype(float), regression="c", nlags="auto")[0])


def _kpss_passes(x: np.ndarray) -> bool:
    if np.std(x) == 0.0:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kpss(x.astype(float), regression="c", nlags="auto")[1]) >= ALPHA


def calibrate(p_success: float, n: int, rng) -> dict:
    """Empirical KPSS null for iid binary series of this length and success probability."""
    stats_ = np.array([_kpss_stat(rng.random(n) < p_success) for _ in range(N_SIM)])
    asymptotic = 0.463                      # statsmodels' 5% critical value, constant regression
    return {"p_success": p_success, "n": n, "n_sim": N_SIM,
            "empirical_q95": float(np.quantile(stats_, 0.95)),
            "asymptotic_crit_5pct": asymptotic,
            "false_rejection_rate_at_asymptotic": float((stats_ > asymptotic).mean()),
            "median_stat": float(np.median(stats_))}


def _eight_run_streams(seed: int) -> list[np.ndarray]:
    """The eight-run pool, as used by the main 2x2 arm."""
    out = []
    for k in range(8):
        game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
        roster = [QLearningAgent(name=f"Q{k}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95, epsilon=1.0,
                                 epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=seed * 100 + 10 * k),
                  AllD(f"D{k}")]
        out.append(run_match(game, roster, rounds=ROUNDS,
                             seed=seed * 100 + k)["actions"][:, 0])
    return out


def main() -> None:
    rng = np.random.default_rng(20260901)
    print("=== KPSS on binary series: is the asymptotic threshold calibrated? ===")

    # Success probabilities spanning what the real post-transient series show.
    cells = [calibrate(p, WINDOW, rng) for p in (0.02, 0.05, 0.10, 0.25, 0.50)]
    for c in cells:
        print(f"  p = {c['p_success']:.2f}  empirical 95th pct {c['empirical_q95']:.3f}  "
              f"against asymptotic {c['asymptotic_crit_5pct']:.3f}  "
              f"-> rejects {c['false_rejection_rate_at_asymptotic']:.1%} of stationary series")

    fr = float(np.mean([c["false_rejection_rate_at_asymptotic"] for c in cells]))
    print(f"\n  mean false-rejection rate on stationary binary series: {fr:.1%}")

    print("\n=== Does the pool gap follow the paper's own diagnosis? ===")
    six = json.loads((OUT / "stationarity_summary.json").read_text(
        encoding="utf-8"))["public_goods"]["summary"]["post_transient"]
    six_rate = six["kpss_fails_to_reject_stationarity"] / six["n_series"]
    print(f"  six-run pool  : {six['kpss_fails_to_reject_stationarity']}/{six['n_series']} "
          f"= {six_rate:.3f} stationary  (rate 3.05%)")

    passes = total = 0
    for seed in EIGHT_RUN_SEEDS:
        for s in _eight_run_streams(seed):
            passes += int(_kpss_passes(s[BURN_IN:]))
            total += 1
        if seed % 10 == 9:
            print(f"    [{seed + 1} seeds] {passes}/{total} stationary so far", flush=True)
    eight_rate = passes / total
    print(f"  eight-run pool: {passes}/{total} = {eight_rate:.3f} stationary  (rate 4.20%)")

    direction = ("consistent: the pool with more non-stationary series has the higher rate"
                 if eight_rate < six_rate else
                 "not consistent: the higher-rate pool is no less stationary")
    print(f"\n  {direction}")

    payload = {
        "description": "Simulated KPSS null for binary series, and the stationarity of the two "
                       "null-control pools as a candidate explanation for their differing rates.",
        "provenance": stamp(), "alpha": ALPHA, "window": WINDOW, "n_sim": N_SIM,
        "calibration": cells,
        "mean_false_rejection_rate": fr,
        "pools": {"six_run": {"stationary_fraction": six_rate,
                              "n_series": six["n_series"], "fpr": 0.0305},
                  "eight_run": {"stationary_fraction": eight_rate, "n_series": total,
                                "seeds": len(EIGHT_RUN_SEEDS), "fpr": 0.0420}},
        "verdict": direction,
    }
    (OUT / "kpss_calibration_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT / 'kpss_calibration_summary.json'}")


if __name__ == "__main__":
    main()
