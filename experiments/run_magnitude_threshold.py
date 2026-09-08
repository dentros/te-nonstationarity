"""Would a magnitude threshold have been a simpler guardrail than the precondition?

The paper reports that the ablation flags every null-control pair, but never says how large
those false-positive transfer entropies are. If they were all far below the values of genuine
links, a practitioner could discard them with a magnitude cutoff and would need neither the
transient exclusion nor block conditioning. That is the obvious cheaper alternative, and it has
to be measured rather than dismissed.

This script measures the three distributions the comparison needs, on the public-goods roster:

  1. null-control pairs on the full series   -- the ablation's false positives
  2. null-control pairs post-transient       -- the recommended procedure's residual
  3. structurally connected pairs            -- genuine links, the values a cutoff must keep

A magnitude threshold is viable only if (1) separates from (3). Reporting the overlap settles
the question either way, and the sensitivity cost of any separating cutoff is read off directly.

Writes results/magnitude_threshold_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from provenance import stamp
from run_conditional_te import _conditional_te, _streams

SEEDS = list(range(20))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
ALPHA = 0.05
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _te(x: np.ndarray, y: np.ndarray) -> float:
    """Unconditional lag-1 transfer entropy, the same estimator used throughout."""
    return _conditional_te(x, y, np.zeros(len(x), dtype=np.int64))


def _quantiles(v: np.ndarray) -> dict:
    q = [0, 5, 25, 50, 75, 95, 100]
    return {f"q{p:02d}": float(np.percentile(v, p)) for p in q} | {
        "mean": float(v.mean()), "n": int(v.size)}


def main() -> None:
    full: list[float] = []
    post: list[float] = []

    for seed in SEEDS:
        streams = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        for (i, j) in pairs[:N_PAIRS]:
            x, y = streams[i], streams[j]
            full.append(_te(x, y))
            post.append(_te(x[BURN_IN:], y[BURN_IN:]))
        print(f"  [seed {seed}] done", flush=True)

    f, p = np.asarray(full), np.asarray(post)

    # Genuine links come from the stored real-roster sweep rather than being recomputed here:
    # they are the six structurally connected pairs over the 100 seeds already reported.
    src = json.loads((OUT / "all_experiments_summary.json").read_text(encoding="utf-8"))
    connected = {"0->1", "1->0", "0->4", "4->0", "1->4", "4->1"}
    genuine = np.asarray([v["bits"] for r in src["per_seed"]
                          for k, v in r["te_burnin_real_by_pair"].items() if k in connected])

    # A cutoff at the largest false positive is the most permissive one that removes them all.
    cutoff = float(f.max())
    kept = float((genuine > cutoff).mean())

    out = {
        "description": "Magnitude of transfer entropy on null-control pairs, against the "
                       "magnitude of structurally connected pairs, to test whether a simple "
                       "cutoff would substitute for the stationarity precondition.",
        "provenance": stamp(),
        "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN,
        "pairs_per_seed": N_PAIRS, "alpha": ALPHA,
        "null_control_full_series": _quantiles(f),
        "null_control_post_transient": _quantiles(p),
        "genuine_links_post_transient": _quantiles(genuine),
        "cutoff_removing_all_false_positives": cutoff,
        "fraction_of_genuine_links_surviving_that_cutoff": kept,
        "overlap": {
            "genuine_below_max_false_positive": int((genuine <= cutoff).sum()),
            "genuine_total": int(genuine.size),
        },
    }
    (OUT / "magnitude_threshold_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Magnitude of the ablation's false positives ===")
    for label, v in (("null, full series", f), ("null, post-transient", p),
                     ("genuine links", genuine)):
        print(f"  {label:22s} median {np.median(v):.6f}  q95 {np.percentile(v, 95):.6f}  "
              f"max {v.max():.6f}")
    print(f"\n  cutoff removing every false positive: {cutoff:.6f} bits")
    print(f"  genuine links surviving it: {kept:.1%}")
    print(f"\nWrote {OUT / 'magnitude_threshold_summary.json'}")


if __name__ == "__main__":
    main()
