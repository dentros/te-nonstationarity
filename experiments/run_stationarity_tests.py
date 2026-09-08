"""
Formal stationarity diagnostics on the analysed windows.

The paper argues that excluding the exploration transient removes a *known* source of
non-stationarity, and is careful to say that this does not establish stationarity. This script
supplies the missing diagnostic. For every action series used in the transfer-entropy analysis
we run two complementary tests on the post-transient window and, for contrast, on the full
series:

  ADF  (Augmented Dickey-Fuller)  H0: a unit root is present   -> small p favours stationarity
  KPSS (Kwiatkowski et al.)       H0: the series is stationary -> small p favours non-stationarity

They are run as a pair on purpose. ADF has low power against near-unit-root alternatives, so
"ADF rejects" alone is weak evidence; agreement between the two is what carries information.
The four possible outcomes are labelled explicitly in the output.

This bears directly on the congestion residual. If the post-transient congestion windows are
flagged non-stationary while the public-goods ones are not, the residual false-positive rate has
a concrete explanation rather than a conjecture.

Writes results/stationarity_summary.json.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from gamebrains.agents.classic import AllD
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.congestion import CongestionGame
from gamebrains.games.public_goods import PublicGoodsGame

SEEDS = list(range(100))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
ALPHA = 0.05
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def _pgg_streams(seed: int) -> list[np.ndarray]:
    """Action streams of the learning agent from independent, non-interacting runs."""
    out = []
    for k in range(N_STREAMS):
        game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
        roster = [
            QLearningAgent(name=f"Q{k}", n_states=game.n_states, n_actions=game.n_actions,
                           alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                           epsilon_decay=0.9995, seed=seed * 100 + 10 * k),
            AllD(f"D{k}"),
        ]
        out.append(run_match(game, roster, rounds=ROUNDS, seed=seed * 100 + k)["actions"][:, 0])
    return out


def _congestion_streams(seed: int) -> list[np.ndarray]:
    """Same, for the congestion game."""
    out = []
    for k in range(N_STREAMS):
        game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
        roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95,
                                 epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=(seed * 1000 + k) * 100 + i)
                  for i in range(4)]
        out.append(run_match(game, roster, rounds=ROUNDS, seed=seed * 1000 + k)["actions"][:, 0])
    return out


def _tests(x: np.ndarray) -> dict:
    """ADF and KPSS on one series, with the joint verdict spelled out."""
    x = np.asarray(x, dtype=float)
    if np.std(x) == 0.0:
        # A constant series has no unit root and no trend; the tests are undefined on it.
        return {"constant": True, "adf_p": None, "kpss_p": None, "verdict": "constant series"}
    with warnings.catch_warnings():
        # Both tests warn when the p-value is outside their interpolation table; that is
        # expected here and the clipped value is still the correct one-sided conclusion.
        warnings.simplefilter("ignore")
        adf_p = float(adfuller(x, autolag="AIC")[1])
        kpss_p = float(kpss(x, regression="c", nlags="auto")[1])
    adf_stationary = adf_p < ALPHA          # rejects unit root
    kpss_stationary = kpss_p >= ALPHA       # fails to reject stationarity
    if adf_stationary and kpss_stationary:
        verdict = "stationary (both agree)"
    elif not adf_stationary and not kpss_stationary:
        verdict = "non-stationary (both agree)"
    elif adf_stationary and not kpss_stationary:
        verdict = "conflicting: ADF stationary, KPSS not"
    else:
        verdict = "conflicting: KPSS stationary, ADF not"
    return {"constant": False, "adf_p": adf_p, "kpss_p": kpss_p,
            "adf_stationary": bool(adf_stationary),
            "kpss_stationary": bool(kpss_stationary), "verdict": verdict}


def sweep(builder, label: str) -> dict:
    windows = {"full": (0, ROUNDS), "post_transient": (BURN_IN, ROUNDS)}
    per_series: list[dict] = []
    for seed in SEEDS:
        streams = builder(seed)
        for k, s in enumerate(streams):
            for wname, (lo, hi) in windows.items():
                r = _tests(s[lo:hi])
                r.update({"seed": seed, "stream": k, "window": wname})
                per_series.append(r)
        print(f"[{label} seed {seed}] done")

    summary = {}
    for wname in windows:
        rows = [r for r in per_series if r["window"] == wname and not r["constant"]]
        n = len(rows)
        summary[wname] = {
            "n_series": n,
            "n_constant": sum(1 for r in per_series
                              if r["window"] == wname and r["constant"]),
            "adf_rejects_unit_root": sum(r["adf_stationary"] for r in rows),
            "kpss_fails_to_reject_stationarity": sum(r["kpss_stationary"] for r in rows),
            "both_agree_stationary": sum(r["adf_stationary"] and r["kpss_stationary"]
                                         for r in rows),
            "both_agree_nonstationary": sum((not r["adf_stationary"])
                                            and (not r["kpss_stationary"]) for r in rows),
            "median_adf_p": float(np.median([r["adf_p"] for r in rows])) if n else None,
            "median_kpss_p": float(np.median([r["kpss_p"] for r in rows])) if n else None,
        }
    return {"summary": summary, "per_series": per_series}


def main() -> None:
    pgg = sweep(_pgg_streams, "public_goods")
    cong = sweep(_congestion_streams, "congestion")

    out = {
        "description": "ADF and KPSS stationarity diagnostics on the action series entering the "
                       "transfer-entropy analysis, for the full series and the post-transient "
                       "window",
        "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN, "alpha": ALPHA,
        "adf_null": "unit root present (small p favours stationarity)",
        "kpss_null": "series is stationary (small p favours non-stationarity)",
        "public_goods": pgg, "congestion": cong,
    }
    with open(OUT / "stationarity_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== Stationarity diagnostics ===")
    for label, res in (("public_goods", pgg), ("congestion", cong)):
        print(f"\n  {label}")
        for wname, d in res["summary"].items():
            print(f"    {wname:15s} n={d['n_series']:3d}  "
                  f"ADF rejects UR: {d['adf_rejects_unit_root']:3d}  "
                  f"KPSS says stationary: {d['kpss_fails_to_reject_stationarity']:3d}  "
                  f"both stationary: {d['both_agree_stationary']:3d}  "
                  f"both non-stat: {d['both_agree_nonstationary']:3d}")
            print(f"    {'':15s} median ADF p={d['median_adf_p']:.4g}  "
                  f"median KPSS p={d['median_kpss_p']:.4g}")
    print(f"\nWrote {OUT / 'stationarity_summary.json'}")


if __name__ == "__main__":
    main()
