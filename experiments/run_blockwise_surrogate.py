"""Which half of the conditioning arm does the work: the conditioning, or the surrogate?

Section IV-F changes two things at once. It adds a training-time index Z to the conditioning
set, and it restricts the surrogate to permute the source within each block rather than across
the whole series. The reported rate cannot say which change is responsible, and the distinction
matters for the paper's own generalization: Section IV-D concludes from two failed surrogates
that "any construction that works by breaking the correspondence between two series will fail
here for the same reason these two did". Within-block permutation also breaks that
correspondence, and it also preserves the drift, so if it alone reaches the nominal region then
IV-D's generalization is refuted by IV-F and the honest statement is narrower.

The missing cell is one run: the ordinary unconditional statistic on the full untrimmed series,
tested against within-block permutation surrogates. Four cells make the comparison complete.

  1  unconditional TE, whole-series permutation     the ablation, expected near 100%
  2  unconditional TE, within-block permutation     the missing cell
  3  conditional TE, whole-series permutation       conditioning without the matched null
  4  conditional TE, within-block permutation       the published arm

Cell 2 against cell 1 isolates the surrogate. Cell 3 against cell 1 isolates the conditioning.
Cell 4 is what the paper reports. Run on both games so the answer is not specific to the one
where the remedy already worked.

Writes results/blockwise_surrogate_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GB = _HERE.parents[2] / "gametheoretic platform"
if str(_GB) not in sys.path:
    sys.path.insert(0, str(_GB))

from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.congestion import CongestionGame

from provenance import stamp
from run_conditional_te import _blocks, _conditional_te, _streams

SEEDS = list(range(100))
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
N_BLOCKS = 32
ALPHA = 0.05
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _congestion_streams(seed: int) -> list[np.ndarray]:
    out = []
    for k in range(N_STREAMS):
        game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
        roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95, epsilon=1.0,
                                 epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=(seed * 1000 + k) * 100 + i)
                  for i in range(4)]
        out.append(run_match(game, roster, rounds=ROUNDS,
                             seed=seed * 1000 + k)["actions"][:, 0])
    return out


def p_value(x, y, rng, *, condition: bool, blockwise: bool) -> float:
    """Two independent switches: what enters the conditioning set, and how the source is permuted."""
    z = _blocks(len(x), N_BLOCKS) if condition else np.zeros(len(x), dtype=np.int64)
    observed = _conditional_te(x, y, z)

    if blockwise:
        b = _blocks(len(x), N_BLOCKS)
        order = np.argsort(b, kind="stable")
        bounds = np.searchsorted(b[order], np.arange(N_BLOCKS + 1))
        segs = [order[bounds[i]:bounds[i + 1]] for i in range(N_BLOCKS)]

    null = np.empty(N_SURROGATES)
    y_s = y.copy()
    for s in range(N_SURROGATES):
        if blockwise:
            for seg in segs:
                if len(seg) > 1:
                    y_s[seg] = y[rng.permutation(seg)]
            null[s] = _conditional_te(x, y_s, z)
        else:
            null[s] = _conditional_te(x, rng.permutation(y), z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


CELLS = [("1_uncond_whole", False, False),
         ("2_uncond_blockwise", False, True),
         ("3_cond_whole", True, False),
         ("4_cond_blockwise", True, True)]


def sweep(builder, label: str) -> dict:
    hits = {c: 0 for c, _, _ in CELLS}
    per_seed = {c: [] for c, _, _ in CELLS}
    total = 0

    for seed in SEEDS:
        streams = builder(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        seed_hits = {c: 0 for c, _, _ in CELLS}

        for (i, j) in pairs[:N_PAIRS]:
            x, y = streams[i], streams[j]
            for cell, cond, block in CELLS:
                p = p_value(x, y, np.random.default_rng(seed * 977 + i * 31 + j),
                            condition=cond, blockwise=block)
                if p < ALPHA:
                    hits[cell] += 1
                    seed_hits[cell] += 1
            total += 1

        for cell, _, _ in CELLS:
            per_seed[cell].append(seed_hits[cell] / N_PAIRS)
        print(f"  [{label} seed {seed}] " +
              "  ".join(f"{c.split('_', 1)[0]}:{seed_hits[c]:2d}" for c, _, _ in CELLS),
              flush=True)

    n = total          # incremented once per pair, not once per pair-and-cell
    out = {}
    for cell, cond, block in CELLS:
        r = np.asarray(per_seed[cell])
        out[cell] = {"conditioned": cond, "blockwise_surrogate": block,
                     "n_significant": hits[cell], "n_pairs": n,
                     "fraction": hits[cell] / n, "seed_mean": float(r.mean()),
                     "seed_sd": float(r.std(ddof=1)), "per_seed_rates": per_seed[cell]}
    return out


def main() -> None:
    results = {}
    for label, builder in (("public_goods", _streams), ("congestion", _congestion_streams)):
        print(f"\n=== {label} ===")
        results[label] = sweep(builder, label)

    payload = {
        "description": "Separating the two changes the conditioning arm makes at once: adding a "
                       "training-time index to the conditioning set, and restricting the "
                       "surrogate to permute within blocks. Null control, full untrimmed series.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "n_blocks": N_BLOCKS,
        "pairs_per_seed": N_PAIRS, "surrogates_per_pair": N_SURROGATES, "alpha": ALPHA,
        "results": results,
    }
    (OUT / "blockwise_surrogate_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Full untrimmed series, null control ===")
    print(f"  {'cell':22s} {'cond':>5s} {'block':>6s}  " +
          "  ".join(f"{g:>14s}" for g in results))
    for cell, cond, block in CELLS:
        row = "  ".join(f"{results[g][cell]['n_significant']:4d}/"
                        f"{results[g][cell]['n_pairs']:<4d}={results[g][cell]['fraction']:.3f}"
                        for g in results)
        print(f"  {cell:22s} {str(cond):>5s} {str(block):>6s}  {row}")
    print(f"\nWrote {OUT / 'blockwise_surrogate_summary.json'}")


if __name__ == "__main__":
    main()
