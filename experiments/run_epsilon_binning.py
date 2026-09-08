"""Does it matter whether blocks are placed by the clock or by the driver?

Section IV-F conditions transfer entropy on a discretization of training time, cutting the series
into blocks of equal duration. That is the obvious choice, but it is not the only one. The quantity
that actually drives the drift is the exploration rate, and epsilon decays geometrically, so equal
intervals in time are very unequal in epsilon: the first block spans most of the anneal, the last
spans almost none of it.

This script compares the two placements at matched block counts on the same null control. Blocks
are either equal-width in time, as in run_conditional_te.py, or equal-width in epsilon, which
produces short blocks early where epsilon moves quickly and long blocks late where it barely moves.
Everything else is held fixed, including the seeds, the streams, the pair selection and the
within-block permutation surrogate.

The paper previously reported a comparison here whose numbers could not be traced to any stored
result, so it is measured properly.

Writes results/epsilon_binning_summary.json.

Run with the GameBrains venv interpreter, from this directory:
    "<...>/gamebrains/.venv/Scripts/python.exe" run_epsilon_binning.py [n_seeds]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from provenance import write_raw, write_summary
from run_conditional_te import _blocks, _conditional_te, _p_value, _streams

N_SEEDS_DEFAULT = 10
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
ALPHA = 0.05
BLOCK_COUNTS = (4, 8, 16)

# The schedule the Q-learners actually run, from case_study.run_qlearning_experiment.
EPS_START, EPS_MIN, EPS_DECAY = 1.0, 0.02, 0.9995

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def epsilon_schedule(rounds: int) -> np.ndarray:
    """Exploration rate at each round, the driver the conditioning is meant to remove."""
    return np.maximum(EPS_MIN, EPS_START * EPS_DECAY ** np.arange(rounds))


def epsilon_blocks(rounds: int, n_blocks: int) -> np.ndarray:
    """Block index per round, equal-width in epsilon rather than in time.

    Rounds at the epsilon floor all fall in the lowest bin, which is the intended behaviour: once
    exploration stops changing there is no drift left to separate, so those rounds belong together.
    """
    eps = epsilon_schedule(rounds)
    edges = np.linspace(EPS_MIN, EPS_START, n_blocks + 1)
    idx = np.clip(np.digitize(eps, edges[1:-1], right=False), 0, n_blocks - 1)
    # Relabel so block ids are contiguous from zero even if a bin is empty.
    _, z = np.unique(idx, return_inverse=True)
    return z.astype(np.int64)


def epsilon_quantile_blocks(rounds: int, n_blocks: int) -> np.ndarray:
    """Block index per round, equal-count in epsilon rather than equal-width.

    This is the other obvious way to bin on the driver, and it behaves very differently. A third of
    the run sits exactly at the epsilon floor, so the lowest quantiles are all the same value and
    that entire stretch collapses into one block, leaving the remaining blocks to be spent inside
    the floor region where there is no drift to separate. It is included because the distinction
    turns out to matter: conditioning on the driver is not by itself sufficient, the partition has
    to put its resolution where the driver actually moves.
    """
    eps = epsilon_schedule(rounds)
    edges = np.quantile(eps, np.linspace(0.0, 1.0, n_blocks + 1))[1:-1]
    idx = np.clip(np.searchsorted(edges, eps), 0, n_blocks - 1)
    _, z = np.unique(idx, return_inverse=True)
    return z.astype(np.int64)


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else N_SEEDS_DEFAULT
    schemes = {}
    for nb in BLOCK_COUNTS:
        schemes[("time", nb)] = _blocks(ROUNDS, nb)
        schemes[("epsilon", nb)] = epsilon_blocks(ROUNDS, nb)
        schemes[("epsquantile", nb)] = epsilon_quantile_blocks(ROUNDS, nb)

    raw_path = OUT / "epsilon_binning_pairs.jsonl"
    if raw_path.exists():
        raw_path.unlink()          # a fresh sweep starts a fresh record

    hits = {k: 0 for k in schemes}
    total = 0
    for seed in range(n_seeds):
        t0 = time.time()
        full = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        pairs = pairs[:N_PAIRS]
        rows = []
        for (i, j) in pairs:
            row = {"seed": seed, "source": j, "target": i}
            for key, z in schemes.items():
                p = _p_value(full[i], full[j], z, np.random.default_rng(seed * 977 + i * 31 + j))
                row[f"p_{key[0]}_{key[1]}"] = p
                hits[key] += int(p < ALPHA)
            rows.append(row)
            total += 1
        # Append each seed as it finishes, so an interrupted sweep still leaves a usable record.
        write_raw(raw_path, rows, append=True)
        print(f"[seed {seed}] {time.time() - t0:.0f}s  " + "  ".join(
            f"{s[:4]}{nb}:{hits[(s, nb)] / total:.2f}" for (s, nb) in schemes), flush=True)

    results = {}
    for (scheme, nb), n_sig in hits.items():
        z = schemes[(scheme, nb)]
        sizes = np.bincount(z)
        results[f"{scheme}_{nb}"] = {
            "scheme": scheme, "n_blocks_requested": nb,
            "n_blocks_realized": int(z.max()) + 1,
            "block_sizes": sizes.tolist(),
            "n_significant": n_sig, "n_pairs": total, "fraction": n_sig / total,
        }

    write_summary(OUT / "epsilon_binning_summary.json",
                  {"description": "Null-control false-positive rate of block-conditioned transfer "
                                  "entropy with blocks placed by equal time versus equal epsilon, "
                                  "on the full untrimmed series.",
                   "seeds": list(range(n_seeds)), "rounds": ROUNDS, "alpha": ALPHA,
                   "schedule": {"eps_start": EPS_START, "eps_min": EPS_MIN,
                                "eps_decay": EPS_DECAY},
                   "results": results},
                  raw_file=raw_path)

    print(f"\n=== Block placement, null control, full series, {n_seeds} seeds, "
          f"{total} pairs ===")
    print(f"{'blocks':>7} {'by time':>10} {'eps width':>11} {'eps quantile':>14}")
    for nb in BLOCK_COUNTS:
        t = results[f"time_{nb}"]["fraction"]
        e = results[f"epsilon_{nb}"]["fraction"]
        q = results[f"epsquantile_{nb}"]["fraction"]
        print(f"{nb:>7} {t:>10.3f} {e:>11.3f} {q:>14.3f}")
    print(f"\nWrote {OUT / 'epsilon_binning_summary.json'}")


if __name__ == "__main__":
    main()
