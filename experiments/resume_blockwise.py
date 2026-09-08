"""Finish the 100-seed blockwise sweep after the process was killed mid-run, and write the JSON.

`run_blockwise_surrogate.py` writes its summary only at the end, so a kill at congestion seed 62
left 163 completed seeds recorded in the log and nothing in `results/`. Nothing needs recomputing:
the sweep draws its pairs from `default_rng(seed + 4242)` and each surrogate test from
`default_rng(seed * 977 + i * 31 + j)`, so a seed's result depends on the seed alone. Seeds already
in the log are exact, and the missing ones can be computed later and merged without bias.

This reads the per-seed counts out of the log, computes whichever congestion seeds are missing,
checkpoints each one as it lands so a second kill costs at most one seed, and writes the summary
in the same shape `run_blockwise_surrogate.py` would have written.

    py resume_blockwise.py            compute at most 20 more seeds, then stop
    py resume_blockwise.py --all      keep going until all 100 are present
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from provenance import stamp
from run_blockwise_surrogate import (CELLS, N_BLOCKS, N_PAIRS, N_STREAMS, N_SURROGATES, ROUNDS,
                                     _congestion_streams, p_value)

SEEDS = list(range(100))
LOG = _HERE / "logs_blockwise_surrogate_100seed.txt"
CKPT = _HERE / "results" / "blockwise_checkpoint.jsonl"
OUT = _HERE / "results" / "blockwise_surrogate_summary.json"
CELL_NAMES = [c for c, _, _ in CELLS]

# "  [congestion seed 61] 1:20  2: 3  3: 0  4: 0"
LINE = re.compile(r"\[(\w+) seed (\d+)\]\s+1:\s*(\d+)\s+2:\s*(\d+)\s+3:\s*(\d+)\s+4:\s*(\d+)")


def from_log() -> dict[str, dict[int, list[int]]]:
    got: dict[str, dict[int, list[int]]] = {"public_goods": {}, "congestion": {}}
    if not LOG.exists():
        return got
    for line in LOG.read_text(encoding="utf-8").splitlines():
        m = LINE.search(line)
        if m:
            got[m.group(1)][int(m.group(2))] = [int(m.group(i)) for i in range(3, 7)]
    return got


def from_checkpoint() -> dict[str, dict[int, list[int]]]:
    got: dict[str, dict[int, list[int]]] = {"public_goods": {}, "congestion": {}}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                got[r["game"]][r["seed"]] = r["hits"]
    return got


def one_seed(seed: int) -> list[int]:
    """Identical to the sweep's inner loop, including every random draw."""
    streams = _congestion_streams(seed)
    rng = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    rng.shuffle(pairs)

    hits = [0, 0, 0, 0]
    for (i, j) in pairs[:N_PAIRS]:
        x, y = streams[i], streams[j]
        for c, (_, cond, block) in enumerate(CELLS):
            p = p_value(x, y, np.random.default_rng(seed * 977 + i * 31 + j),
                        condition=cond, blockwise=block)
            if p < 0.05:
                hits[c] += 1
    return hits


def summarise(per_seed: dict[int, list[int]]) -> dict:
    seeds = sorted(per_seed)
    out = {}
    for c, (name, cond, block) in enumerate(CELLS):
        rates = np.array([per_seed[s][c] / N_PAIRS for s in seeds])
        total = sum(per_seed[s][c] for s in seeds)
        out[name] = {"conditioned": cond, "blockwise_surrogate": block,
                     "n_significant": total, "n_pairs": len(seeds) * N_PAIRS,
                     "fraction": total / (len(seeds) * N_PAIRS),
                     "seed_mean": float(rates.mean()), "seed_sd": float(rates.std(ddof=1)),
                     "per_seed_rates": rates.tolist()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="do not stop after the batch limit")
    ap.add_argument("--batch", type=int, default=20)
    args = ap.parse_args()

    have = from_log()
    for game, d in from_checkpoint().items():
        have[game].update(d)

    missing = [s for s in SEEDS if s not in have["congestion"]]
    print(f"  public_goods: {len(have['public_goods'])}/100 seeds")
    print(f"  congestion:   {len(have['congestion'])}/100 seeds, {len(missing)} to compute")

    todo = missing if args.all else missing[:args.batch]
    CKPT.parent.mkdir(exist_ok=True)
    for n, seed in enumerate(todo, 1):
        hits = one_seed(seed)
        have["congestion"][seed] = hits
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"game": "congestion", "seed": seed, "hits": hits}) + "\n")
        print(f"  [congestion seed {seed}] " +
              "  ".join(f"{i + 1}:{h:2d}" for i, h in enumerate(hits)) +
              f"   ({n}/{len(todo)})", flush=True)

    still = [s for s in SEEDS if s not in have["congestion"]]
    if still:
        print(f"\n  {len(still)} congestion seeds still missing; run again to continue.")
        return

    payload = {
        "description": "Separating the two changes the conditioning arm makes at once: adding a "
                       "training-time index to the conditioning set, and restricting the "
                       "surrogate to permute within blocks. Null control, full untrimmed series.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "n_blocks": N_BLOCKS,
        "pairs_per_seed": N_PAIRS, "surrogates_per_pair": N_SURROGATES, "alpha": 0.05,
        "resumed": "seeds recorded in logs_blockwise_surrogate_100seed.txt before the run was "
                   "killed at congestion seed 62; the remainder computed by resume_blockwise.py. "
                   "Each seed's result depends only on its own seed, so the two halves are the "
                   "same numbers the uninterrupted run would have produced.",
        "results": {g: summarise(have[g]) for g in ("public_goods", "congestion")},
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Full untrimmed series, null control, 100 seeds, 2,000 pairs ===")
    print(f"  {'cell':22s} {'public_goods':>18s} {'congestion':>18s}")
    for name in CELL_NAMES:
        row = "  ".join(f"{payload['results'][g][name]['n_significant']:5d}/2000"
                        f" = {100 * payload['results'][g][name]['fraction']:6.2f}%"
                        for g in ("public_goods", "congestion"))
        print(f"  {name:22s} {row}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
