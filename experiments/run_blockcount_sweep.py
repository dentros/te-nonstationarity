"""Is 32 blocks a plateau or a crossing? The knob the recommended remedy hangs on.

The within-block surrogate is the construction the paper recommends, and its only free parameter
is the number of blocks. That number was not chosen for it. It came from the sweep in Table VII,
which was run on the conditional statistic, in one game, against the same null control the rate
is then reported on. A reviewer objected that this is a knob tuned on the outcome, and the
objection stands or falls on the shape of the curve.

Block-based surrogates have a monotone limit at each end and the limits are not in dispute. At
one block, permuting within the block is permuting the whole series, which is the failing
construction and reaches 100%. At the other extreme, blocks of two or three rounds admit almost
no permutations, so every surrogate reproduces the observed statistic, the p-value goes to one
and the rate goes to zero. The question is what happens in between. If the rate crosses the size
of the test steeply, then 32 is a value read off where the curve happened to cross and the
recommendation is tuned. If there is a broad flat region near nominal, the choice is not
critical and the construction is usable by someone who did not run this sweep.

Two things are measured. The rate against block count over the whole realizable range, and the
rate under the KPSS-derived partition of Section IV-F.a, which chooses the blocks from the data
and so has no knob at all. If the adaptive partition also lands near nominal, the remedy can be
stated without a magic number.

Null control, full untrimmed series, social dilemma, 10 seeds and 200 pairs per cell. That is
enough to distinguish 100% from 5% and to see the shape, and it is not asked for more.

Writes results/blockcount_sweep_summary.json, checkpointing each seed.

    py run_blockcount_sweep.py            at most 5 more seeds
    py run_blockcount_sweep.py --all      run to completion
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
from run_adaptive_blocks import adaptive_blocks
from run_blockwise_surrogate import p_value
from run_conditional_te import _blocks, _streams

SEEDS = list(range(10))
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
OUT = _HERE / "results" / "blockcount_sweep_summary.json"
CKPT = _HERE / "results" / "blockcount_sweep_checkpoint.jsonl"


def _p_within_block(x, y, z, rng) -> float:
    """Unconditional statistic, source permuted within the blocks of z.

    `p_value` from run_blockwise_surrogate takes the block count from its own module constant, so
    the segments are rebuilt here from an explicit partition. That also lets the adaptive
    partition, whose blocks are unequal, go through the same code path as the uniform ones.
    """
    from run_conditional_te import _conditional_te
    z_flat = np.zeros(len(x), dtype=np.int64)
    observed = _conditional_te(x, y, z_flat)

    order = np.argsort(z, kind="stable")
    bounds = np.searchsorted(z[order], np.arange(int(z.max()) + 2))
    segs = [order[bounds[i]:bounds[i + 1]] for i in range(int(z.max()) + 1)]
    segs = [s for s in segs if len(s) > 1]

    null = np.empty(200)
    y_s = y.copy()
    for s in range(200):
        for seg in segs:
            y_s[seg] = y[rng.permutation(seg)]
        null[s] = _conditional_te(x, y_s, z_flat)
    return float((1 + np.sum(null >= observed)) / 201)


def one_seed(seed: int) -> dict[str, int]:
    streams = _streams(seed)
    pick = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    pick.shuffle(pairs)
    pairs = pairs[:N_PAIRS]

    hits = {str(k): 0 for k in COUNTS}
    hits["adaptive"] = 0
    n_blocks_adaptive = []

    for (i, j) in pairs:
        x, y = streams[i], streams[j]
        for k in COUNTS:
            z = _blocks(len(x), k)
            if _p_within_block(x, y, z, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
                hits[str(k)] += 1
        z_ad = adaptive_blocks(x, y)
        n_blocks_adaptive.append(int(z_ad.max()) + 1)
        if _p_within_block(x, y, z_ad,
                           np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
            hits["adaptive"] += 1

    hits["_adaptive_block_counts"] = n_blocks_adaptive
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=5)
    args = ap.parse_args()

    have = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have[r["seed"]] = r["hits"]

    todo = [s for s in SEEDS if s not in have]
    print(f"  {len(have)}/{len(SEEDS)} seeds done, {len(todo)} to go")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        hits = one_seed(seed)
        have[seed] = hits
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "hits": hits}) + "\n")
        print(f"  [seed {seed}] " + "  ".join(f"{k}:{hits[str(k)]:2d}" for k in COUNTS) +
              f"  adapt:{hits['adaptive']:2d}   ({n})", flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    n_pairs = len(SEEDS) * N_PAIRS
    results = {}
    for key in [str(k) for k in COUNTS] + ["adaptive"]:
        k = sum(have[s][key] for s in SEEDS)
        lo, hi = proportion_confint(k, n_pairs, method="wilson")
        results[key] = {"n_significant": k, "n_pairs": n_pairs, "fraction": k / n_pairs,
                        "wilson_95": [lo, hi],
                        "binom_p_vs_realized_size": st.binomtest(k, n_pairs,
                                                                 REALIZED_SIZE).pvalue}
    counts = [c for s in SEEDS for c in have[s]["_adaptive_block_counts"]]
    results["adaptive"]["median_blocks"] = float(np.median(counts))

    # A plateau means several adjacent settings are all indistinguishable from the test size.
    at_nominal = [key for key in [str(k) for k in COUNTS]
                  if results[key]["binom_p_vs_realized_size"] >= 0.05]
    payload = {
        "description": "False-positive rate of the within-block surrogate against the number of "
                       "blocks, over the whole realizable range, plus the KPSS-derived partition "
                       "which has no knob. Establishes whether 32 sits on a plateau or on a "
                       "crossing.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "pairs_per_seed": N_PAIRS,
        "surrogates_per_pair": 200, "realized_test_size": REALIZED_SIZE,
        "block_counts": list(COUNTS), "results": results,
        "settings_at_nominal": at_nominal,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Within-block surrogate against block count, null control, 200 pairs ===")
    print(f"  {'blocks':>10s} {'rounds/block':>13s} {'rate':>18s} {'95% CI':>16s} {'p':>10s}")
    for k in COUNTS:
        r = results[str(k)]
        print(f"  {k:10d} {ROUNDS // k:13d} {r['n_significant']:6d}/{n_pairs:<5d}="
              f"{100 * r['fraction']:6.2f}% "
              f"[{100 * r['wilson_95'][0]:5.2f},{100 * r['wilson_95'][1]:6.2f}]% "
              f"{r['binom_p_vs_realized_size']:10.3g}")
    r = results["adaptive"]
    print(f"  {'adaptive':>10s} {'median ' + str(int(r['median_blocks'])) + ' blk':>13s} "
          f"{r['n_significant']:6d}/{n_pairs:<5d}={100 * r['fraction']:6.2f}% "
          f"[{100 * r['wilson_95'][0]:5.2f},{100 * r['wilson_95'][1]:6.2f}]% "
          f"{r['binom_p_vs_realized_size']:10.3g}")
    print(f"\n  settings indistinguishable from the test size: {at_nominal}")
    print(f"  -> {'a plateau' if len(at_nominal) >= 3 else 'a crossing, not a plateau'}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
