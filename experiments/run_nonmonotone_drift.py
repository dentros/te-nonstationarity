"""Is it a trend, or is it any time-varying marginal? And where does the remedy stop?

Section IV-K concludes that the test responds to "a deterministic trend in both series". Every
arm supporting that used a monotone mean profile: the anneal itself, the staggered start, the
heterogeneous decay rates, the synthetic 0.50-to-0.021 path, and the rising-against-falling pair.
The mechanism as stated needs less than monotonicity. If knowing where a series sits in its own
trajectory locates the other, the marginals need only be recoverable functions of time.

That distinction decides the scope of the recommendation, not just its wording. Permuting within
blocks works because the marginal is approximately constant inside a block. A marginal that
wanders non-monotonically on a timescale shorter than a block violates exactly that, and the
paper's stated open problem, a single run whose drift has no source the experimenter can write
down, is this case argued rather than measured.

Four mean profiles over the same 12,000 rounds, all Bernoulli, no agents and no game:

  monotone      the anneal, 0.50 -> 0.021. The reference; expected to fail and to be fixed.
  smooth_random an independently drawn smooth path per series, a sum of a few low-frequency
                sinusoids with random phase. Non-monotone, but slow relative to a block.
  fast_wander   the same construction at a frequency high enough that the marginal moves
                appreciably inside a 375-round block, which is where the remedy should break.
  constant      the control, p fixed at the monotone arm's pooled mean.

Each profile is tested with the ablation and with the within-block surrogate at 32 blocks. The
predictions are sharp. If smooth_random fails under the ablation, "shared trend" is the wrong
description and "time-varying marginal" is right. If fast_wander survives the within-block
surrogate, the recommendation has a measured boundary rather than a conceded one.

Writes results/nonmonotone_drift_summary.json.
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
from run_conditional_te import _blocks, _conditional_te

SEEDS = list(range(20))       # 400 pairs per cell, matching run_mi_guardrail's sample.
                              # The contrasts here are 33% against 5%, so this resolves
                              # them with room to spare; the arm is not asked for more.
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
N_BLOCKS = 32
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
DECAY, P_FLOOR, P_START = 0.9995, 0.02, 0.50
BLOCK_LEN = ROUNDS // N_BLOCKS          # 375 rounds
PROFILES = ("monotone", "smooth_random", "fast_wander", "constant")
OUT = _HERE / "results" / "nonmonotone_drift_summary.json"
CKPT = _HERE / "results" / "nonmonotone_drift_checkpoint.jsonl"


def _wander(rng: np.random.Generator, period_rounds: float) -> np.ndarray:
    """A smooth non-monotone path in (0,1), built from three sinusoids with random phase.

    Amplitude is set in logit space and squashed, so the path stays inside (0,1) without
    clipping, which would introduce flat stretches and change the question being asked. The
    mean level matches the monotone arm's pooled mean so the arms are comparable in marginal
    entropy as well as in shape.
    """
    t = np.arange(ROUNDS)
    centre = np.log(0.0998 / (1 - 0.0998))          # logit of the monotone arm's pooled mean
    z = np.zeros(ROUNDS)
    for h in (1.0, 2.0, 3.5):
        z += (1.0 / h) * np.sin(2 * np.pi * h * t / period_rounds + rng.uniform(0, 2 * np.pi))
    z *= 1.6 / np.abs(z).max()                      # a fixed swing in logit units
    return 1.0 / (1.0 + np.exp(-(centre + z)))


def profile(name: str, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(ROUNDS)
    if name == "monotone":
        return P_FLOOR + (P_START - P_FLOOR) * DECAY ** t
    if name == "constant":
        return np.full(ROUNDS, float((P_FLOOR + (P_START - P_FLOOR) * DECAY ** t).mean()))
    if name == "smooth_random":
        return _wander(rng, period_rounds=ROUNDS)            # one slow excursion
    if name == "fast_wander":
        return _wander(rng, period_rounds=BLOCK_LEN * 2.0)   # moves inside a block
    raise ValueError(name)


def _p_value(x, y, blockwise: bool, rng) -> float:
    z = np.zeros(len(x), dtype=np.int64)
    observed = _conditional_te(x, y, z)
    if blockwise:
        b = _blocks(len(x), N_BLOCKS)
        order = np.argsort(b, kind="stable")
        bounds = np.searchsorted(b[order], np.arange(N_BLOCKS + 1))
        segs = [s for s in (order[bounds[i]:bounds[i + 1]] for i in range(N_BLOCKS)) if len(s) > 1]
    null = np.empty(N_SURROGATES)
    y_s = y.copy()
    for s in range(N_SURROGATES):
        if blockwise:
            for seg in segs:
                y_s[seg] = y[rng.permutation(seg)]
            null[s] = _conditional_te(x, y_s, z)
        else:
            null[s] = _conditional_te(x, rng.permutation(y), z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def one_seed(seed: int) -> dict:
    out = {}
    for name in PROFILES:
        gen = np.random.default_rng(seed * 7717 + PROFILES.index(name))
        # Each series gets its own independently drawn path, so nothing is shared but the
        # construction. That is what makes the true directed influence zero.
        streams = [(gen.random(ROUNDS) < profile(name, gen)).astype(np.int8)
                   for _ in range(N_STREAMS)]
        pick = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        pick.shuffle(pairs)
        hits = {"ablation": 0, "within_block": 0}
        for (i, j) in pairs[:N_PAIRS]:
            key = np.random.default_rng(seed * 977 + i * 31 + j)
            for arm, blockwise in (("ablation", False), ("within_block", True)):
                if _p_value(streams[i], streams[j], blockwise,
                            np.random.default_rng(key.integers(1 << 32))) < ALPHA:
                    hits[arm] += 1
        out[name] = hits
    return out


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

    todo = [s for s in SEEDS if s not in have]
    print(f"  block length {BLOCK_LEN} rounds; {len(have)}/{len(SEEDS)} seeds done")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        h = one_seed(seed)
        have[seed] = h
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "hits": h}) + "\n")
        print(f"  [seed {seed:3d}] " + "  ".join(
            f"{p[:9]}:{h[p]['ablation']:2d}/{h[p]['within_block']:2d}" for p in PROFILES)
            + f"   ({n})", flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    n = len(SEEDS) * N_PAIRS
    results = {}
    for p in PROFILES:
        results[p] = {}
        for arm in ("ablation", "within_block"):
            k = sum(have[s][p][arm] for s in SEEDS)
            lo, hi = proportion_confint(k, n, method="wilson")
            results[p][arm] = {
                "n_significant": k, "n_pairs": n, "fraction": k / n,
                "wilson_95": [lo, hi],
                "binom_p_vs_realized_size": st.binomtest(k, n, REALIZED_SIZE).pvalue}

    payload = {
        "description": "Does the failure need a monotone trend, or any time-varying marginal? "
                       "And does the within-block surrogate survive a marginal that moves "
                       "inside a block? Bernoulli series, no agents and no game.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "n_blocks": N_BLOCKS,
        "block_length_rounds": BLOCK_LEN, "pairs_per_seed": N_PAIRS,
        "surrogates_per_pair": N_SURROGATES, "realized_test_size": REALIZED_SIZE,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n=== Mean-profile shape against the remedy, {n} pairs per cell ===")
    print(f"  {'profile':16s} {'ablation':>20s} {'within-block':>22s}")
    for p in PROFILES:
        a, w = results[p]["ablation"], results[p]["within_block"]
        wv = ("at test size" if w["binom_p_vs_realized_size"] >= 0.05
              else "ABOVE" if w["fraction"] > REALIZED_SIZE else "below")
        print(f"  {p:16s} {a['n_significant']:6d}/{n} = {100 * a['fraction']:6.2f}%   "
              f"{w['n_significant']:6d}/{n} = {100 * w['fraction']:6.2f}%  ({wv})")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
