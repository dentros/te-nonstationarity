"""Does the same guardrail matter for mutual information?

The paper tests one guardrail on one measure, which invites the fair objection that transfer
entropy might be a special case. Mutual information is the natural second test, because it is the
only other measure in the paper that produces a significance decision and therefore has a
false-positive rate to measure. Entropy and KL divergence are point estimates; there is no
"false positive" to count for them, which is why this check covers two measures rather than four.

The quantity is the pairwise MI between the action series of two agents drawn from independent,
non-interacting runs, so the true value is zero by construction exactly as in the transfer-entropy
null control. Significance uses the same 200 random-permutation surrogates at alpha = 0.05, and
the same two windows: the full series, and the post-transient tail.

The prediction is that MI fails the same way. If both action probabilities drift with training
time, then pooling over time makes the two series appear dependent, because knowing where you are
in one series tells you where you are in the other. That is a confound of the pooling, not a
property of the agents.

Writes results/mi_guardrail_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from run_conditional_te import _entropy_mm, _streams  # same estimator and same null control

SEEDS = list(range(20))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def _mi(x: np.ndarray, y: np.ndarray) -> float:
    """I(X;Y) = H(X) + H(Y) - H(X,Y) in bits, plug-in with Miller-Madow, binary x and y."""
    hx = _entropy_mm(np.bincount(x, minlength=2))
    hy = _entropy_mm(np.bincount(y, minlength=2))
    hxy = _entropy_mm(np.bincount(x.astype(np.int64) * 2 + y, minlength=4))
    return hx + hy - hxy


def _p_value(x: np.ndarray, y: np.ndarray, rng) -> float:
    observed = _mi(x, y)
    null = np.array([_mi(x, rng.permutation(y)) for _ in range(N_SURROGATES)])
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def sweep(window: str) -> dict:
    lo = 0 if window == "full" else BURN_IN
    per_seed, sig, tot = [], 0, 0
    for seed in SEEDS:
        full = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        hits = 0
        for (i, j) in pairs[:N_PAIRS]:
            p = _p_value(full[i][lo:], full[j][lo:],
                         np.random.default_rng(seed * 977 + i * 31 + j))
            hits += int(p < ALPHA)
        per_seed.append(hits / N_PAIRS)
        sig += hits
        tot += N_PAIRS
        print(f"  [{window} seed {seed}] {hits}/{N_PAIRS}", flush=True)
    rates = np.asarray(per_seed)
    return {"window": window, "n_significant": sig, "n_pairs": tot, "fraction": sig / tot,
            "seed_mean": float(rates.mean()), "seed_sd": float(rates.std(ddof=1)),
            "per_seed_rates": per_seed}


def main() -> None:
    results = {w: sweep(w) for w in ("full", "post")}
    with open(OUT / "mi_guardrail_summary.json", "w", encoding="utf-8") as f:
        json.dump({"description": "Null-control false-positive rate for pairwise mutual "
                                  "information between agents from independent runs, with and "
                                  "without the burn-in exclusion.",
                   "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN, "alpha": ALPHA,
                   "surrogates_per_pair": N_SURROGATES, "results": results}, f, indent=2)
    print("\n=== Mutual information, null control ===")
    for w, r in results.items():
        print(f"  {w:5s}  {r['n_significant']:4d}/{r['n_pairs']:4d} = {r['fraction']:.3f}  "
              f"(seed mean {r['seed_mean']:.3f} +/- {r['seed_sd']:.3f})")
    print(f"\nWrote {OUT / 'mi_guardrail_summary.json'}")


if __name__ == "__main__":
    main()
