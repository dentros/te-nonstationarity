"""Choosing the blocks by a criterion instead of by hand, and weighting them by precision.

Section VIII conditions transfer entropy on a fixed number of equal blocks of training time and
sweeps that number, which leaves the block count an unjustified free parameter. Two refinements
remove it.

**Adaptive blocks.** Rather than fixing the count, split recursively until every block passes a
stationarity test. Start with the whole series; if KPSS rejects stationarity, halve it and recurse
on each half; stop when a block passes or when halving it again would drop below a minimum length
the plug-in estimator can support. The block structure is then a property of the data, and the
stopping rule is the same diagnostic the paper already recommends rather than a number we chose.
Both series are split independently and the two partitions are intersected, so a block boundary
introduced for either series is respected by both.

**Precision weighting.** Conditioning discards every between-block comparison. An alternative is
to keep all blocks but trust them unequally: estimate transfer entropy separately within each
block, bootstrap its variance there, and combine with inverse-variance weights,

    T_hat = sum_b w_b T_b  /  sum_b w_b ,      w_b = 1 / (var_b + eps).

Blocks that are short, or whose actions barely vary, get little say. This retains more of the
data than conditioning does, at the cost of needing a variance estimate per block. Significance
uses the same weighted statistic recomputed on within-block permutations of the source, so the
null respects the block structure exactly as before.

Both are measured on the null control, where the true answer is zero, on the full untrimmed
series where the unconditional statistic reaches 100%.

Writes results/adaptive_blocks_summary.json.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from statsmodels.tsa.stattools import kpss

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from run_conditional_te import _conditional_te, _entropy_mm, _streams

SEEDS = list(range(10))
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
N_BOOT = 60
ALPHA = 0.05
KPSS_ALPHA = 0.05
MIN_BLOCK = 300          # below this the joint table for the plug-in estimator is too sparse
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def _is_stationary(x: np.ndarray) -> bool:
    """KPSS with a constant null. A constant stretch is stationary by definition."""
    if len(x) < 20 or np.std(x) == 0.0:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # p-value outside the interpolation table is expected
        return float(kpss(x.astype(float), regression="c", nlags="auto")[1]) >= KPSS_ALPHA


def _split_points(x: np.ndarray, lo: int, hi: int, out: list) -> None:
    """Recursively halve [lo, hi) until KPSS accepts, recording the boundaries used."""
    if hi - lo < 2 * MIN_BLOCK or _is_stationary(x[lo:hi]):
        return
    mid = (lo + hi) // 2
    out.append(mid)
    _split_points(x, lo, mid, out)
    _split_points(x, mid, hi, out)


def adaptive_blocks(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Block index per round, from the union of the boundaries each series needs."""
    cuts: list[int] = []
    _split_points(x, 0, len(x), cuts)
    _split_points(y, 0, len(y), cuts)
    edges = np.array(sorted({0, len(x)} | set(cuts)))
    z = np.zeros(len(x), dtype=np.int64)
    for b in range(len(edges) - 1):
        z[edges[b]:edges[b + 1]] = b
    return z


def _te_binary(x: np.ndarray, y: np.ndarray) -> float:
    """Unconditional lag-1 transfer entropy on one block (a single-block conditional)."""
    return _conditional_te(x, y, np.zeros(len(x), dtype=np.int64))


def block_weights(x: np.ndarray, y: np.ndarray, z: np.ndarray, rng) -> dict[int, float]:
    """Inverse-variance weight per block, bootstrapped once from the observed data.

    The weights are a property of how much each block can be trusted, not of the particular
    permutation under test, so they are estimated once and held fixed across the surrogates.
    Re-estimating them inside the null loop would mix weight noise into the null distribution
    and would also make the test two orders of magnitude more expensive.
    """
    w = {}
    for b in range(int(z.max()) + 1):
        m = z == b
        if m.sum() < 50:
            continue
        xb, yb, n = x[m], y[m], int(m.sum())
        boot = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = rng.integers(0, n - 1, n - 1)          # resample transitions, keeping pairing
            boot[i] = _te_binary(np.append(xb[idx], xb[-1]), np.append(yb[idx], yb[-1]))
        w[b] = 1.0 / (boot.var(ddof=1) + 1e-9)
    return w


def weighted_te(x: np.ndarray, y: np.ndarray, z: np.ndarray, w: dict[int, float]) -> float:
    """Fixed-weight mean of the per-block transfer entropies."""
    num = den = 0.0
    for b, wb in w.items():
        m = z == b
        num += wb * _te_binary(x[m], y[m])
        den += wb
    return num / den if den else 0.0


def _p_value(stat_fn, x, y, z, rng) -> float:
    observed = stat_fn(x, y, z)
    order = np.argsort(z, kind="stable")
    bounds = np.searchsorted(z[order], np.arange(int(z.max()) + 2))
    null = np.empty(N_SURROGATES)
    y_s = y.copy()
    for s in range(N_SURROGATES):
        for b in range(len(bounds) - 1):
            seg = order[bounds[b]:bounds[b + 1]]
            if len(seg) > 1:
                y_s[seg] = y[rng.permutation(seg)]
        null[s] = stat_fn(x, y_s, z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def main() -> None:
    n_blocks_seen: list[int] = []
    hits = {"adaptive_conditional": 0, "adaptive_weighted": 0}
    tot = 0
    for seed in SEEDS:
        full = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        for (i, j) in pairs[:N_PAIRS]:
            x, y = full[i], full[j]
            z = adaptive_blocks(x, y)
            n_blocks_seen.append(int(z.max()) + 1)
            r1 = np.random.default_rng(seed * 977 + i * 31 + j)
            hits["adaptive_conditional"] += int(
                _p_value(_conditional_te, x, y, z, r1) < ALPHA)
            r2 = np.random.default_rng(seed * 977 + i * 31 + j)
            w = block_weights(x, y, z, np.random.default_rng(seed * 613 + i * 17 + j))
            hits["adaptive_weighted"] += int(
                _p_value(lambda a, b, c: weighted_te(a, b, c, w), x, y, z, r2) < ALPHA)
            tot += 1
        print(f"  [seed {seed}] blocks so far median "
              f"{int(np.median(n_blocks_seen))}  "
              f"cond {hits['adaptive_conditional']}/{tot}  "
              f"wtd {hits['adaptive_weighted']}/{tot}", flush=True)

    blocks = np.asarray(n_blocks_seen)
    summary = {
        "description": "KPSS-driven adaptive blocking and inverse-variance weighted transfer "
                       "entropy on the null control, full untrimmed series.",
        "seeds": SEEDS, "alpha": ALPHA, "kpss_alpha": KPSS_ALPHA,
        "min_block": MIN_BLOCK, "surrogates_per_pair": N_SURROGATES, "bootstrap": N_BOOT,
        "blocks_chosen": {"median": float(np.median(blocks)), "min": int(blocks.min()),
                          "max": int(blocks.max()), "mean": float(blocks.mean())},
        "results": {k: {"n_significant": v, "n_pairs": tot, "fraction": v / tot}
                    for k, v in hits.items()},
    }
    with open(OUT / "adaptive_blocks_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Adaptive blocking, null control, full series ===")
    print(f"  blocks chosen by KPSS: median {np.median(blocks):.0f} "
          f"(range {blocks.min()}-{blocks.max()})")
    for k, v in hits.items():
        print(f"  {k:24s} {v:4d}/{tot:4d} = {v / tot:.3f}")
    print(f"\nWrote {OUT / 'adaptive_blocks_summary.json'}")


if __name__ == "__main__":
    main()
