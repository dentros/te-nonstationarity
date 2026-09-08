"""Does conditioning fix the game where transient exclusion does not?

This closes a hole in the argument rather than adding an arm. The paper reports that excluding
the transient reaches nominal in the social dilemma, 4.20%, and stalls at 11.0% in the
coordination game, and it then offers block conditioning as the remedy that keeps the data. But
that remedy was only ever measured on the social dilemma, which is the game where exclusion had
already worked. The game with the unsolved residual was never given the fix. So the paper
demonstrated a remedy for the case that did not need one and left the case that did untested,
which a reader is entitled to call a gap in the argument rather than a stated limitation.

This runs the identical conditioning sweep of `run_conditional_te.py` on the congestion streams:
same estimator, same block counts, same within-block permutation surrogates, same null control
of pairs drawn from independent non-interacting runs. Only the game changes.

Either outcome is worth having. If conditioning reaches the nominal region here, the paper has a
remedy for the case it identified as unsolved, which is a stronger result than it currently
claims. If it does not, the paper has a measured boundary on when conditioning helps: it removes
drift the experimenter can write down, and the congestion residual is diagnosed as something
else. The second is a negative result, and the paper reports several already.

Writes results/conditional_congestion_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GAMEBRAINS_PARENT = _HERE.parents[2] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.congestion import CongestionGame

from provenance import stamp
from run_conditional_te import _blocks, _conditional_te, _p_value

# Matched to run_conditional_te.py so the two games are directly comparable.
SEEDS = list(range(10))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
BLOCK_COUNTS = (1, 8, 32)          # 1 is the unconditional statistic, the other two bracket it
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _congestion_streams(seed: int) -> list[np.ndarray]:
    """Action streams of one learner from independent, non-interacting congestion runs.

    Identical to the builder in run_length_matched.py and run_stationarity_tests.py, so the
    streams here are the same ones the 11.0% residual and the KPSS diagnostics are computed on.
    """
    out = []
    for k in range(N_STREAMS):
        game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
        roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95,
                                 epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=(seed * 1000 + k) * 100 + i)
                  for i in range(4)]
        out.append(run_match(game, roster, rounds=ROUNDS,
                             seed=seed * 1000 + k)["actions"][:, 0])
    return out


def sweep(window: str) -> dict:
    """window='full' keeps the transient; 'post' is the tail exclusion already reported."""
    lo = 0 if window == "full" else BURN_IN
    hits = {n: 0 for n in BLOCK_COUNTS}
    per_seed = {n: [] for n in BLOCK_COUNTS}
    total = 0

    for seed in SEEDS:
        streams = [s[lo:] for s in _congestion_streams(seed)]
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        seed_hits = {n: 0 for n in BLOCK_COUNTS}

        for (i, j) in pairs[:N_PAIRS]:
            x, y = streams[i], streams[j]
            for nb in BLOCK_COUNTS:
                z = _blocks(len(x), nb)
                p = _p_value(x, y, z, np.random.default_rng(seed * 977 + i * 31 + j))
                if p < ALPHA:
                    hits[nb] += 1
                    seed_hits[nb] += 1
            total += 1

        for nb in BLOCK_COUNTS:
            per_seed[nb].append(seed_hits[nb] / N_PAIRS)
        print(f"  [{window} seed {seed}] " +
              "  ".join(f"{nb}b {seed_hits[nb]:2d}/{N_PAIRS}" for nb in BLOCK_COUNTS),
              flush=True)

    n_pairs = total          # incremented once per pair, not once per pair-and-block
    out = {}
    for nb in BLOCK_COUNTS:
        r = np.asarray(per_seed[nb])
        out[str(nb)] = {"n_blocks": nb, "n_significant": hits[nb], "n_pairs": n_pairs,
                        "fraction": hits[nb] / n_pairs,
                        "seed_mean": float(r.mean()), "seed_sd": float(r.std(ddof=1)),
                        "per_seed_rates": per_seed[nb]}
    return out


def main() -> None:
    print("=== Block-conditioned TE on the congestion game, null control ===")
    results = {"full_series": sweep("full"), "post_transient": sweep("post")}

    payload = {
        "description": "Block-conditioned transfer entropy on the congestion null control, the "
                       "game where transient exclusion alone stalls at 11.0%. Identical "
                       "protocol to run_conditional_te.py, which measured only the social "
                       "dilemma.",
        "provenance": stamp(),
        "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN,
        "pairs_per_seed": N_PAIRS, "surrogates_per_pair": N_SURROGATES,
        "alpha": ALPHA, "block_counts": list(BLOCK_COUNTS),
        "results": results,
    }
    (OUT / "conditional_congestion_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    print("\n  window          " + "".join(f"{nb:>10}b" for nb in BLOCK_COUNTS))
    for w, cells in results.items():
        print(f"  {w:15s} " + "".join(f"{cells[str(nb)]['fraction']:>10.3f} "
                                      for nb in BLOCK_COUNTS))
    print(f"\nWrote {OUT / 'conditional_congestion_summary.json'}")


if __name__ == "__main__":
    main()
