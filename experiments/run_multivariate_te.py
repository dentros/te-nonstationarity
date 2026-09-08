"""Is the failure an artefact of bivariate analysis?

Everything in the paper is bivariate at lag 1, and the discussion says so. The objection that
follows is fair and unaddressed: if every series in the pool carries the same annealing trend,
then conditioning the statistic on a third series might absorb that common component, and the
spurious dependence could vanish without any of the remedies the paper proposes. If so, the
result is a property of the bivariate estimator rather than of the surrogate procedure, and the
paper's scope is much narrower than it claims.

The test costs nothing new. `_conditional_te(x, y, z)` already takes a conditioning variable;
the paper uses a block index for z, and here z is instead the action series of one or two other
runs from the same pool. Those runs anneal on the same schedule, so they carry the same
deterministic trend, which is exactly what makes them the candidate confound-absorber.

  bivariate            T(Y -> X), the ablation. Expected near 100%.
  conditioned on 1     T(Y -> X | W), W another run's series from the same seed's pool.
  conditioned on 2     T(Y -> X | W1, W2), the joint of two others, cardinality 4.

All on the full untrimmed series, so nothing is discarded and the only thing that changes is
what enters the conditioning set. Whatever the answer, it is worth having: if the multivariate
arms fall to nominal then the paper's claim needs restricting to bivariate practice, and if they
do not then the failure survives the correction a reviewer would reach for first.

Note on occupancy: conditioning on two binary series takes the joint table to 2x2x2x4 = 32 cells
over 12,000 samples, which is comfortable. The one-condition case is 16 cells.

Writes results/multivariate_te_summary.json, checkpointing each seed.

    py run_multivariate_te.py            at most 25 more seeds
    py run_multivariate_te.py --all      run to completion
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
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
ARMS = ("bivariate", "conditioned_on_1", "conditioned_on_2")
OUT = _HERE / "results" / "multivariate_te_summary.json"
CKPT = _HERE / "results" / "multivariate_te_checkpoint.jsonl"


def _p_value(x, y, z, rng) -> float:
    """Source permuted, conditioning set held fixed, which is the standard construction."""
    observed = _conditional_te(x, y, z)
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = _conditional_te(x, rng.permutation(y), z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def one_seed(seed: int) -> dict[str, int]:
    streams = _streams(seed)
    pick = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    pick.shuffle(pairs)
    pairs = pairs[:N_PAIRS]

    hits = {a: 0 for a in ARMS}
    for (i, j) in pairs:
        x, y = streams[i], streams[j]
        others = [k for k in range(N_STREAMS) if k not in (i, j)]
        w1 = streams[others[0]]
        w2 = streams[others[1]]
        zs = {
            "bivariate": np.zeros(len(x), dtype=np.int64),
            "conditioned_on_1": w1.astype(np.int64),
            "conditioned_on_2": (w1.astype(np.int64) * 2 + w2.astype(np.int64)),
        }
        for arm, z in zs.items():
            if _p_value(x, y, z,
                        np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
                hits[arm] += 1
    return hits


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
                have[r["seed"]] = r["hits"]

    todo = [s for s in SEEDS if s not in have]
    print(f"  {len(have)}/{len(SEEDS)} seeds done, {len(todo)} to go")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        hits = one_seed(seed)
        have[seed] = hits
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "hits": hits}) + "\n")
        print(f"  [seed {seed:3d}] " + "  ".join(f"{a.split('_')[0][:5]}:{hits[a]:2d}"
                                                for a in ARMS) + f"   ({n})", flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    n = len(SEEDS) * N_PAIRS
    results = {}
    for a in ARMS:
        k = sum(have[s][a] for s in SEEDS)
        lo, hi = proportion_confint(k, n, method="wilson")
        results[a] = {"n_significant": k, "n_pairs": n, "fraction": k / n,
                      "wilson_95": [lo, hi],
                      "binom_p_vs_realized_size": st.binomtest(k, n, REALIZED_SIZE).pvalue}

    payload = {
        "description": "Does conditioning on other runs from the same pool absorb the shared "
                       "annealing trend and remove the spurious dependence? Null control, full "
                       "untrimmed series, nothing discarded; only the conditioning set changes.",
        "provenance": stamp(), "seeds": SEEDS, "pairs_per_seed": N_PAIRS,
        "surrogates_per_pair": N_SURROGATES, "realized_test_size": REALIZED_SIZE,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Multivariate conditioning on other runs, null control, 2,000 pairs ===")
    for a in ARMS:
        r = results[a]
        verdict = ("at the size of the test" if r["binom_p_vs_realized_size"] >= 0.05
                   else "above it" if r["fraction"] > REALIZED_SIZE else "below it")
        print(f"  {a:18s} {r['n_significant']:5d}/{n} = {100 * r['fraction']:6.2f}%  "
              f"[{100 * r['wilson_95'][0]:.2f}, {100 * r['wilson_95'][1]:.2f}]%  "
              f"p = {r['binom_p_vs_realized_size']:.3g}  {verdict}")
    surv = results["conditioned_on_2"]["binom_p_vs_realized_size"] < 0.05 and \
        results["conditioned_on_2"]["fraction"] > REALIZED_SIZE
    print(f"\n  -> the failure {'SURVIVES' if surv else 'DOES NOT survive'} multivariate "
          f"conditioning on co-drifting series")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
