"""The remedy the paper names and does not run: estimate across runs instead of over time.

Section V observes that ensemble estimators sidestep the stationarity requirement by estimating
across repeated realizations rather than pooling over time, that independent training runs are
the natural multi-agent analogue of experimental trials, and that they are cheap to generate.
It then does not run one. Since the congestion residual is the paper's central unresolved
problem and this is the one method that could address it, that gap is worth closing.

**Construction.** Pooling over time is what forces the stationarity assumption: samples from
round 100 and round 11,900 are treated as draws from one distribution, and under an anneal they
are not. The ensemble estimator never pools over time. At each round t it takes one sample from
each of E independent runs, all at the same t and therefore from the same distribution whatever
that distribution is, estimates the conditional mutual information from those E samples, and
averages the per-round estimates. Non-stationarity across t is then irrelevant by construction
rather than by preprocessing.

**Null model.** Trial shuffling: permute which run supplies the source, once per surrogate, so
each series keeps its own temporal structure and its own trend while the correspondence between
source and target runs is destroyed. That is exactly the null the null control embodies.

**Bias.** Per-round estimates from E samples over 8 cells are heavily biased, and averaging does
not remove it. It does not need to be removed. The surrogate passes through the same estimator
with the same cell occupancy, so the bias is common to the statistic and its null distribution
and cancels in the comparison, which is the same argument the paper already makes for the
Miller-Madow offset. Point estimates from this arm are therefore not interpretable as magnitudes
and we do not report them as such; the false-positive rate is what it measures.

Run on both games, on the full untrimmed series, against the pooled statistic on the same data.

Writes results/ensemble_te_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GB = _HERE.parents[2] / "gametheoretic platform"
if str(_GB) not in sys.path:
    sys.path.insert(0, str(_GB))

from gamebrains.agents.classic import AllD
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.congestion import CongestionGame
from gamebrains.games.public_goods import PublicGoodsGame

from provenance import stamp
from run_conditional_te import _conditional_te, _p_value

# The ensemble is over seeds, so seeds are realizations here rather than replications. 50 gives
# a workable per-round sample; the 30 ordered stream pairs are the units the rate is computed on.
N_ENSEMBLE = 50
ROUNDS = 12000
N_STREAMS = 6
N_SURROGATES = 200
STRIDE = 2                     # every other round; adjacent rounds carry almost the same sample
N_POOLED_CHECK = 10            # realizations used for the pooled comparison, which needs no precision
ALPHA = 0.05
LOG2 = float(np.log(2.0))
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _pgg_stream(seed: int, k: int) -> np.ndarray:
    game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
    roster = [QLearningAgent(name=f"Q{k}", n_states=game.n_states, n_actions=game.n_actions,
                             alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                             epsilon_decay=0.9995, seed=seed * 100 + 10 * k),
              AllD(f"D{k}")]
    return run_match(game, roster, rounds=ROUNDS, seed=seed * 100 + k)["actions"][:, 0]


def _congestion_stream(seed: int, k: int) -> np.ndarray:
    game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
    roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states, n_actions=game.n_actions,
                             alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                             epsilon_decay=0.9995, seed=(seed * 1000 + k) * 100 + i)
              for i in range(4)]
    return run_match(game, roster, rounds=ROUNDS, seed=seed * 1000 + k)["actions"][:, 0]


def _entropy_rows(counts: np.ndarray) -> np.ndarray:
    """Miller-Madow entropy in bits for each column of a (cells, rounds) count table."""
    n = counts.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = counts / n
        terms = np.where(counts > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
    h = -terms.sum(axis=0)
    occupied = (counts > 0).sum(axis=0)
    return h + (occupied - 1) / (2.0 * n * LOG2)


def ensemble_te(X: np.ndarray, Y: np.ndarray) -> float:
    """T(Y -> X) estimated across the ensemble at each round, then averaged over rounds.

    X and Y are (E, T). No pooling over time occurs at any point, which is what removes the
    stationarity requirement.
    """
    ts = np.arange(0, X.shape[1] - 1, STRIDE)
    nt = ts.size
    sym = (X[:, ts + 1] * 4 + X[:, ts] * 2 + Y[:, ts]).astype(np.int64)

    # One bincount over the whole (ensemble, round) block: cell c at round t lands at c*nt + t.
    flat = sym * nt + np.arange(nt, dtype=np.int64)
    counts = np.bincount(flat.ravel(), minlength=8 * nt).reshape(8, nt)

    c = counts.reshape(2, 2, 2, nt)                 # axes: x_next, x_prev, y_prev, round
    h_xn_xp = _entropy_rows(c.sum(axis=2).reshape(4, nt))
    h_yp_xp = _entropy_rows(c.sum(axis=0).reshape(4, nt))
    h_xp = _entropy_rows(c.sum(axis=(0, 2)).reshape(2, nt))
    h_all = _entropy_rows(counts)
    return float(np.mean(h_xn_xp + h_yp_xp - h_xp - h_all))


def ensemble_p_value(X: np.ndarray, Y: np.ndarray, rng) -> float:
    """Trial shuffling: permute which run supplies the source, once per surrogate."""
    observed = ensemble_te(X, Y)
    e = X.shape[0]
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = ensemble_te(X, Y[rng.permutation(e)])
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def sweep(builder, label: str) -> dict:
    print(f"  building {N_ENSEMBLE} realizations of {N_STREAMS} streams for {label}", flush=True)
    # streams[k] is (E, T): the same stream index across the ensemble of independent runs.
    streams = [np.stack([builder(seed, k) for seed in range(N_ENSEMBLE)])
               for k in range(N_STREAMS)]

    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    ens_hits = pooled_hits = 0
    per_pair = []

    for (i, j) in pairs:
        X, Y = streams[i], streams[j]
        p_ens = ensemble_p_value(X, Y, np.random.default_rng(977 * i + 31 * j))

        # The pooled statistic on the same data, for comparison. A subsample of the ensemble
        # suffices: the pooled rate is at or near 100% and needs no precision to establish.
        pooled = 0
        for e in range(N_POOLED_CHECK):
            x, y = X[e], Y[e]
            z = np.zeros(len(x), dtype=np.int64)
            if _p_value(x, y, z, np.random.default_rng(e * 977 + i * 31 + j)) < ALPHA:
                pooled += 1

        ens_hits += int(p_ens < ALPHA)
        pooled_hits += pooled
        per_pair.append({"source": j, "target": i, "ensemble_p": p_ens,
                         "pooled_flagged": pooled, "pooled_n": N_POOLED_CHECK})
        print(f"    pair {j}->{i}: ensemble p = {p_ens:.4f}   "
              f"pooled {pooled}/{N_POOLED_CHECK} flagged", flush=True)

    return {"n_pairs": len(pairs),
            "ensemble": {"n_significant": ens_hits, "n_tests": len(pairs),
                         "fraction": ens_hits / len(pairs)},
            "pooled": {"n_significant": pooled_hits, "n_tests": len(pairs) * N_POOLED_CHECK,
                       "fraction": pooled_hits / (len(pairs) * N_POOLED_CHECK)},
            "per_pair": per_pair}


def main() -> None:
    results = {}
    for label, builder in (("public_goods", _pgg_stream), ("congestion", _congestion_stream)):
        print(f"\n=== {label} ===")
        results[label] = sweep(builder, label)

    payload = {
        "description": "Ensemble transfer entropy estimated across independent runs at matched "
                       "rounds, never pooling over time, against the pooled statistic on the "
                       "same data. Null control on the full untrimmed series.",
        "provenance": stamp(),
        "ensemble_size": N_ENSEMBLE, "rounds": ROUNDS, "stride": STRIDE,
        "surrogates_per_pair": N_SURROGATES, "alpha": ALPHA,
        "null_model": "trial shuffling: permute the run supplying the source, once per surrogate",
        "results": results,
    }
    (OUT / "ensemble_te_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Full untrimmed series, null control ===")
    print(f"  {'game':16s} {'ensemble':>18s} {'pooled':>18s}")
    for label, r in results.items():
        e, p = r["ensemble"], r["pooled"]
        print(f"  {label:16s} {e['n_significant']:4d}/{e['n_tests']:<4d} = {e['fraction']:.3f}   "
              f"{p['n_significant']:5d}/{p['n_tests']:<5d} = {p['fraction']:.3f}")
    print(f"\nWrote {OUT / 'ensemble_te_summary.json'}")


if __name__ == "__main__":
    main()
