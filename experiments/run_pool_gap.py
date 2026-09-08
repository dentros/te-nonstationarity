"""Why do the two null-control pools give different rates?

The eight-run pool returns 4.20% and the six-run pool 3.05% for the same quantity, a gap the
paper flags at p = 0.022 and leaves unexplained. Two candidates have been eliminated: clustering,
via design effects near 1.0, and differing residual non-stationarity, since the eight-run pool
is if anything the more stationary. A third has never been tested, and it is the one the two
designs actually differ in.

The pools differ in three ways at once. Runs per pool, 8 against 6. Pairs drawn per seed, 30
against 20. And, as a consequence, the fraction of available ordered pairs used: 30 of the 56 a
pool of 8 admits, against 20 of the 30 a pool of 6 admits, so 54% against 67%. That third
difference changes how often a given run is reused across the pairs of one seed, which is a
different quantity from the design effect and is not measured by it.

This isolates each factor by holding the others fixed. From one pool of 8 runs per seed:

  A  8 runs, 30 pairs   the eight-run arm as published
  B  8 runs, 20 pairs   pair count matched to the six-run arm, run count unchanged
  C  6 runs, 20 pairs   the six-run arm as published, drawn from the same trajectories
  D  6 runs, 30 pairs   the reverse, using all but a few of what 6 runs admit

If the rate follows run count, A and B agree and both exceed C. If it follows pair count, A and
D agree. If neither, the gap is sampling noise that survived a significance test, which happens
at p = 0.022 about one time in forty-five.

Writes results/pool_gap_summary.json.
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

from gamebrains.agents.classic import AllD
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.public_goods import PublicGoodsGame

from provenance import stamp
from run_conditional_te import _p_value

SEEDS = list(range(60))
ROUNDS = 12000
BURN_IN = 8000
N_SURROGATES = 200
ALPHA = 0.05
CELLS = [("A", 8, 30), ("B", 8, 20), ("C", 6, 20), ("D", 6, 30)]
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _streams(seed: int, n_runs: int) -> list[np.ndarray]:
    """The first n_runs of the eight-run pool, so every cell draws the same trajectories."""
    out = []
    for k in range(n_runs):
        game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
        roster = [QLearningAgent(name=f"Q{k}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95, epsilon=1.0,
                                 epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=seed * 100 + 10 * k),
                  AllD(f"D{k}")]
        out.append(run_match(game, roster, rounds=ROUNDS,
                             seed=seed * 100 + k)["actions"][:, 0])
    return out


def main() -> None:
    cache: dict[int, list[np.ndarray]] = {}
    results = {}

    for label, n_runs, n_pairs in CELLS:
        hits = total = 0
        per_seed = []
        for seed in SEEDS:
            if seed not in cache:
                cache[seed] = _streams(seed, 8)
            streams = [s[BURN_IN:] for s in cache[seed][:n_runs]]

            rng = np.random.default_rng(seed + 4242)
            pairs = [(i, j) for i in range(n_runs) for j in range(n_runs) if i != j]
            rng.shuffle(pairs)
            seed_hits = 0
            for (i, j) in pairs[:n_pairs]:
                x, y = streams[i], streams[j]
                z = np.zeros(len(x), dtype=np.int64)
                if _p_value(x, y, z, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
                    seed_hits += 1
            hits += seed_hits
            total += n_pairs
            per_seed.append(seed_hits / n_pairs)

        r = np.asarray(per_seed)
        avail = n_runs * (n_runs - 1)
        results[label] = {"runs": n_runs, "pairs_per_seed": n_pairs,
                          "pairs_available": avail, "fraction_used": n_pairs / avail,
                          "n_significant": hits, "n_pairs": total, "fraction": hits / total,
                          "seed_mean": float(r.mean()), "seed_sd": float(r.std(ddof=1)),
                          "per_seed_rates": per_seed}
        print(f"  {label}: {n_runs} runs, {n_pairs} pairs ({n_pairs / avail:.0%} of available)"
              f"  ->  {hits}/{total} = {hits / total:.4f}", flush=True)

    a, b, c, d = (np.asarray(results[k]["per_seed_rates"]) for k in "ABCD")
    from scipy import stats as st
    tests = {
        "A_vs_C_published_gap": st.ttest_ind(a, c, equal_var=False),
        "A_vs_B_pair_count_only": st.ttest_ind(a, b, equal_var=False),
        "B_vs_C_run_count_only": st.ttest_ind(b, c, equal_var=False),
        "A_vs_D_run_count_only": st.ttest_ind(a, d, equal_var=False),
    }
    print("\n  seed-level Welch tests:")
    out_tests = {}
    for k, t in tests.items():
        out_tests[k] = {"t": float(t.statistic), "p": float(t.pvalue)}
        print(f"    {k:26s} t = {t.statistic:+.3f}  p = {t.pvalue:.3f}")

    payload = {
        "description": "Isolating run count from pair count as the source of the difference "
                       "between the two null-control pools. All cells drawn from the same "
                       "trajectories so nothing else varies.",
        "provenance": stamp(), "seeds": SEEDS, "burn_in": BURN_IN, "alpha": ALPHA,
        "results": results, "tests": out_tests,
    }
    (OUT / "pool_gap_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT / 'pool_gap_summary.json'}")


if __name__ == "__main__":
    main()
