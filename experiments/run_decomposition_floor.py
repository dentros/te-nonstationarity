"""The same floor question, asked of all four cells of the decomposition.

`run_estimator_floor.py` showed that on the post-transient window the observed 3.05% is
indistinguishable from what the estimator returns on series that are stationary and independent
by construction. The identical objection applies to the decomposition table, and in one cell it
applies harder. Conditioning on 32 blocks takes the joint table from 8 cells to 256, over the
same 12,000 samples, so the conditional cells are exactly where near-empty cells and ties in the
surrogate distribution should bite worst. The paper currently calls the conditioning-only cells
"measurably below nominal" at 0.90% and 2.85%. If the floor is there too, that phrase attributes
to the construction something the estimator did on its own.

Stationary Bernoulli series at the drifting arm's pooled mean, the same marginal the synthetic
const-marginal arm uses, run through all four cells of Table VI. Independent and stationary by
construction, so every rate here is a floor and nothing here is a property of a remedy.

40 seeds and 800 pairs per cell, which separates 1% from 5% comfortably and is not asked to do
more than that.

Writes results/decomposition_floor_summary.json, checkpointing each seed.

    py run_decomposition_floor.py            at most 15 more seeds
    py run_decomposition_floor.py --all      run to completion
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

from provenance import stamp
from run_blockwise_surrogate import CELLS, N_BLOCKS, N_PAIRS, N_STREAMS, N_SURROGATES, p_value

SEEDS = list(range(40))
ROUNDS = 12000
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
DECAY, P_FLOOR, P_START = 0.9995, 0.02, 0.50
OUT = _HERE / "results" / "decomposition_floor_summary.json"
CKPT = _HERE / "results" / "decomposition_floor_checkpoint.jsonl"

# What the paper reports for the same four cells on the real series, social dilemma.
OBSERVED = {"1_uncond_whole": (2000, 2000), "2_uncond_blockwise": (105, 2000),
            "3_cond_whole": (18, 2000), "4_cond_blockwise": (101, 2000)}


def _pbar() -> float:
    t = np.arange(ROUNDS)
    return float((P_FLOOR + (P_START - P_FLOOR) * DECAY ** t).mean())


def one_seed(seed: int, p: float) -> dict[str, int]:
    gen = np.random.default_rng(seed * 3571 + 5)
    streams = [(gen.random(ROUNDS) < p).astype(np.int8) for _ in range(N_STREAMS)]

    pick = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    pick.shuffle(pairs)

    hits = {c: 0 for c, _, _ in CELLS}
    for (i, j) in pairs[:N_PAIRS]:
        for cell, cond, block in CELLS:
            if p_value(streams[i], streams[j],
                       np.random.default_rng(seed * 977 + i * 31 + j),
                       condition=cond, blockwise=block) < ALPHA:
                hits[cell] += 1
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=15)
    args = ap.parse_args()

    have = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have[r["seed"]] = r["hits"]

    p = _pbar()
    todo = [s for s in SEEDS if s not in have]
    print(f"  stationary Bernoulli at p = {p:.4f}, {N_BLOCKS} blocks where conditioned")
    print(f"  {len(have)}/{len(SEEDS)} seeds done, {len(todo)} to go")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        hits = one_seed(seed, p)
        have[seed] = hits
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "hits": hits}) + "\n")
        print(f"  [seed {seed:3d}] " + "  ".join(f"{c.split('_')[0]}:{hits[c]:2d}"
                                                for c, _, _ in CELLS) + f"   ({n})", flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    results = {}
    for cell, cond, block in CELLS:
        k = sum(have[s][cell] for s in SEEDS)
        n = len(SEEDS) * N_PAIRS
        lo, hi = proportion_confint(k, n, method="wilson")
        obs_k, obs_n = OBSERVED[cell]
        fisher = st.fisher_exact([[obs_k, obs_n - obs_k], [k, n - k]])
        results[cell] = {
            "conditioned": cond, "blockwise_surrogate": block,
            "floor": {"n_significant": k, "n_pairs": n, "fraction": k / n,
                      "wilson_95": [lo, hi],
                      "binom_p_vs_realized_size": st.binomtest(k, n, REALIZED_SIZE).pvalue},
            "observed_public_goods": {"n_significant": obs_k, "n_pairs": obs_n,
                                      "fraction": obs_k / obs_n},
            "observed_vs_floor_fisher_p": float(fisher[1]),
        }

    payload = {
        "description": "The floor each cell of the four-way decomposition imposes on its own, "
                       "measured on stationary independent Bernoulli series at the pooled "
                       "marginal of the drifting arm. Any cell whose observed rate is not "
                       "distinguishable from its floor is reporting the estimator, not a remedy.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "marginal": p,
        "n_blocks": N_BLOCKS, "pairs_per_seed": N_PAIRS,
        "surrogates_per_pair": N_SURROGATES, "realized_test_size": REALIZED_SIZE,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== Floor per cell, stationary and independent by construction, p = {p:.4f} ===")
    print(f"  {'cell':22s} {'floor':>16s} {'observed (PGG)':>16s} {'Fisher p':>10s}  reading")
    for cell, _, _ in CELLS:
        r = results[cell]
        f_, o_ = r["floor"], r["observed_public_goods"]
        read = ("the observed rate IS the floor" if r["observed_vs_floor_fisher_p"] >= 0.05
                else "the observed rate is below/above its own floor")
        print(f"  {cell:22s} {f_['n_significant']:4d}/{f_['n_pairs']:<5d}="
              f"{100 * f_['fraction']:5.2f}% {o_['n_significant']:5d}/{o_['n_pairs']:<5d}="
              f"{100 * o_['fraction']:5.2f}% {r['observed_vs_floor_fisher_p']:10.3g}  {read}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
