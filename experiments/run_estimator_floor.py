"""Is the post-transient rate conservative because of the guardrail, or because of the estimator?

The paper reports 61/2000 = 3.05% on the post-transient window and calls the procedure
measurably conservative, p = 3e-5 against the realized test size of 10/201. That reading assumes
two things it does not check. It assumes the post-transient series are exchangeable, when KPSS
calls 4.3% of them non-stationary. And it assumes the discrete plug-in statistic against 200
permutation surrogates has no conservatism of its own at these marginals.

The second assumption is the one at risk. The post-transient marginal is about p = 0.010, so a
4,000-round window carries roughly forty ones, and the joint table the estimator builds has eight
cells. Ties in the surrogate distribution and near-empty cells both push a permutation test
towards under-rejection, and neither has anything to do with excluding a transient. The synthetic
arms already run in Section IV-J sit at p = 0.0998 and p = 0.0753 and return 5.80% and 5.15%, but
those are an order of magnitude less extreme and say nothing about this regime.

This measures the floor directly. For each seed we take the six real post-transient series,
record each one's marginal, and generate a stationary Bernoulli series with exactly that marginal
and the same length. The synthetic series are independent by construction and stationary by
construction, so any shortfall below the realized size is the estimator and the surrogate
procedure, not the guardrail. Comparing that floor with the observed 3.05% says how much of the
shortfall the paper may attribute to its own recommendation.

Writes results/estimator_floor_summary.json, checkpointing each seed.

    py run_estimator_floor.py             at most 25 more seeds
    py run_estimator_floor.py --all       run to completion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st
from statsmodels.stats.proportion import proportion_confint

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GB = _HERE.parents[2] / "gametheoretic platform"
if str(_GB) not in sys.path:
    sys.path.insert(0, str(_GB))

from provenance import stamp
from run_conditional_te import _conditional_te, _streams

SEEDS = list(range(100))
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
OBSERVED = (61, 2000)          # the post-transient rate this floor is compared against
OUT = _HERE / "results" / "estimator_floor_summary.json"
CKPT = _HERE / "results" / "estimator_floor_checkpoint.jsonl"


def _p_value(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    z = np.zeros(len(x), dtype=np.int64)
    observed = _conditional_te(x, y, z)
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = _conditional_te(x, rng.permutation(y), z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def one_seed(seed: int) -> dict:
    """Six stationary series whose marginals are exactly those of the six real ones."""
    real = [s[BURN_IN:] for s in _streams(seed)]
    marginals = [float(s.mean()) for s in real]

    gen = np.random.default_rng(seed * 6271 + 11)
    synth = [(gen.random(len(real[k])) < marginals[k]).astype(np.int8)
             for k in range(N_STREAMS)]

    pick = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    pick.shuffle(pairs)

    hits = 0
    for (i, j) in pairs[:N_PAIRS]:
        if _p_value(synth[i], synth[j],
                    np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
            hits += 1
    return {"hits": hits, "n_pairs": N_PAIRS, "marginals": marginals}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=25)
    args = ap.parse_args()

    have = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have[r["seed"]] = r["result"]

    todo = [s for s in SEEDS if s not in have]
    print(f"  {len(have)}/100 seeds done, {len(todo)} to go")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        res = one_seed(seed)
        have[seed] = res
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "result": res}) + "\n")
        print(f"  [seed {seed:3d}] {res['hits']:2d}/20  "
              f"p_bar={np.mean(res['marginals']):.4f}   ({n})", flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    k = sum(have[s]["hits"] for s in SEEDS)
    n = sum(have[s]["n_pairs"] for s in SEEDS)
    marg = [m for s in SEEDS for m in have[s]["marginals"]]
    lo, hi = proportion_confint(k, n, method="wilson")
    p_size = st.binomtest(k, n, REALIZED_SIZE).pvalue
    # Is the observed post-transient rate distinguishable from this floor?
    obs_k, obs_n = OBSERVED
    fisher = st.fisher_exact([[obs_k, obs_n - obs_k], [k, n - k]])

    payload = {
        "description": "False-positive rate of the same test on stationary Bernoulli series whose "
                       "marginals match the real post-transient series exactly, series for series. "
                       "Independent and stationary by construction, so any shortfall below the "
                       "realized test size belongs to the estimator and the surrogate procedure "
                       "rather than to the guardrail.",
        "provenance": stamp(), "seeds": SEEDS, "burn_in": BURN_IN,
        "pairs_per_seed": N_PAIRS, "surrogates_per_pair": N_SURROGATES,
        "realized_test_size": REALIZED_SIZE,
        "marginal": {"mean": float(np.mean(marg)), "median": float(np.median(marg)),
                     "min": float(np.min(marg)), "max": float(np.max(marg))},
        "floor": {"n_significant": k, "n_pairs": n, "fraction": k / n,
                  "wilson_95": [lo, hi], "binom_p_vs_realized_size": p_size},
        "observed_post_transient": {"n_significant": obs_k, "n_pairs": obs_n,
                                    "fraction": obs_k / obs_n},
        "observed_vs_floor_fisher_p": float(fisher[1]),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Estimator floor: stationary, independent, marginals matched ===")
    print(f"  marginal p: mean {np.mean(marg):.4f}, range "
          f"[{np.min(marg):.4f}, {np.max(marg):.4f}]")
    print(f"  floor                 {k:4d}/{n} = {100 * k / n:.2f}%  "
          f"CI [{100 * lo:.2f}, {100 * hi:.2f}]%  vs size p = {p_size:.3g}")
    print(f"  observed post-transient {obs_k:4d}/{obs_n} = {100 * obs_k / obs_n:.2f}%")
    print(f"  observed vs floor: Fisher p = {fisher[1]:.3g}")
    verdict = ("the shortfall is the ESTIMATOR, not the guardrail"
               if fisher[1] >= 0.05 else
               "the guardrail is conservative beyond the estimator's own floor")
    print(f"  -> {verdict}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
