"""The titration in the game that motivated needing a better remedy.

Every sensitivity figure in the paper comes from the social dilemma. That is the game where
excluding the transient already reaches the size of the test, so it is not the game the
recommendation exists for. The coordination game is: exclusion stalls at 11.80% there, and the
within-block surrogate is the only construction that reaches nominal. But "reaches nominal" is a
calibration claim, and Section IV-B argues twice that calibration without sensitivity establishes
nothing, because a test that never fires scores perfectly on a null control. Applying that
standard to our own recommendation, the 5.50% has no sensitivity evidence behind it at all.

This is the same experiment as run_effect_size_titration.py with the game swapped: the coupling
is written into a target drawn from the congestion null control, and the same four procedures
are compared on identical pairs. If the within-block surrogate is well powered here, the
recommendation holds in the game that needs it. If it is not, that is the finding and it belongs
in the abstract rather than in a limitation.

Writes results/titration_congestion_summary.json, checkpointing per seed.

    py run_titration_congestion.py            at most 4 more seeds
    py run_titration_congestion.py --all      run to completion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GB = _HERE.parents[2] / "gametheoretic platform"
if str(_GB) not in sys.path:
    sys.path.insert(0, str(_GB))

from provenance import stamp
from run_blockwise_surrogate import _congestion_streams
from run_effect_size_titration import _arms, couple

SEEDS = list(range(10))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
COUPLINGS = (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
ALPHA = 0.05
OUT = _HERE / "results" / "titration_congestion_summary.json"
CKPT = _HERE / "results" / "titration_congestion_checkpoint.jsonl"
ARMS = ("ablation", "recommended", "conditioned", "within_block")


def one_seed(seed: int) -> dict:
    streams = _congestion_streams(seed)
    rng = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    rng.shuffle(pairs)
    pairs = pairs[:N_PAIRS]

    hits = {f"{c:g}": {a: 0 for a in ARMS} for c in COUPLINGS}
    pvals = {f"{c:g}": {a: [] for a in ARMS} for c in COUPLINGS}

    for (i, j) in pairs:
        x0, y = streams[i], streams[j]
        for c in COUPLINGS:
            key = f"{c:g}"
            x = couple(x0, y, c, np.random.default_rng(seed * 31337 + i * 131 + j + int(c * 1e4)))
            arms = _arms(x, y, seed * 977 + i * 31 + j)
            for a in ARMS:
                pvals[key][a].append(arms[a])
                if arms[a] < ALPHA:
                    hits[key][a] += 1
    return {"hits": hits, "p_values": pvals, "n_pairs": N_PAIRS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    have = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have[r["seed"]] = r["result"]

    todo = [s for s in SEEDS if s not in have]
    print(f"  {len(have)}/{len(SEEDS)} seeds done, {len(todo)} to go")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        res = one_seed(seed)
        have[seed] = res
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "result": res}) + "\n")
        line = "  ".join(f"c={c:g}:{res['hits'][f'{c:g}']['within_block']:2d}"
                         for c in COUPLINGS)
        print(f"  [seed {seed}] within-block  {line}   ({n})", flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    total = len(SEEDS) * N_PAIRS
    results = {}
    for c in COUPLINGS:
        key = f"{c:g}"
        entry = {"coupling": c}
        for a in ARMS:
            k = sum(have[s]["hits"][key][a] for s in SEEDS)
            entry[a] = {"n_significant": k, "n_pairs": total, "fraction": k / total}
        # Paired McNemar, within-block against each alternative, on identical pairs.
        w = np.concatenate([np.asarray(have[s]["p_values"][key]["within_block"]) < ALPHA
                            for s in SEEDS])
        for other in ("recommended", "conditioned"):
            o = np.concatenate([np.asarray(have[s]["p_values"][key][other]) < ALPHA
                                for s in SEEDS])
            b, d = int((w & ~o).sum()), int((~w & o).sum())
            entry[f"mcnemar_vs_{other}"] = {
                "within_block_only": b, "other_only": d,
                "p": float(st.binomtest(b, b + d, 0.5).pvalue) if b + d else 1.0}
        results[key] = entry

    payload = {
        "description": "Effect-size titration in the coordination game, the game the "
                       "recommendation exists for. Same construction as the social-dilemma "
                       "titration with the game swapped; four procedures on identical pairs.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN,
        "pairs_per_seed": N_PAIRS, "couplings": list(COUPLINGS), "alpha": ALPHA,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Titration, coordination game, 10 seeds, 200 pairs per cell ===")
    print(f"  {'c':>6s} {'ablation':>9s} {'excluded':>9s} {'conditioned':>12s} "
          f"{'within-blk':>11s}  {'McN vs excl':>12s}")
    for c in COUPLINGS:
        r = results[f"{c:g}"]
        print(f"  {c:6g} " + "".join(f"{100 * r[a]['fraction']:8.1f}%" for a in ARMS) +
              f"   b={r['mcnemar_vs_recommended']['within_block_only']:3d} "
              f"d={r['mcnemar_vs_recommended']['other_only']:3d} "
              f"p={r['mcnemar_vs_recommended']['p']:.3g}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
