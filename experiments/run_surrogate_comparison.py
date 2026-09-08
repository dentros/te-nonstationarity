"""
Does the choice of surrogate construction fix the failure?

The ablation in run_all_experiments.py shows that a random-permutation surrogate is defeated by
a trend the two series share: permuting the source destroys its temporal structure entirely, so
the unpermuted pair looks anomalously predictable even when the two agents never interacted.

A circular time-shift surrogate does not have that blind spot by construction. It preserves the
source's own temporal structure, including any monotone trend, and only breaks its alignment
with the target. If the diagnosis is right, substituting this surrogate should restore
calibration on the null control without needing the burn-in exclusion at all.

This script tests that prediction directly. For both games, on the null control only (where the
true answer is known to be zero), it compares:

  * permutation surrogate, transient included   -- the failure case
  * time-shift surrogate,  transient included   -- same data, different surrogate
  * permutation surrogate, transient excluded   -- the burn-in remedy, for reference

Writes results/surrogate_comparison_summary.json.

Run with the GameBrains venv interpreter:
    "<gametheoretic platform>/gamebrains/.venv/Scripts/python.exe" run_surrogate_comparison.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from gamebrains.agents.classic import AllD
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.congestion import CongestionGame
from gamebrains.games.public_goods import PublicGoodsGame
from gamebrains.metrics.information import _te_bits

SEEDS = list(range(100))
ROUNDS = 12000
BURN_IN = 8000
N_SURROGATES = 200
ALPHA = 0.05
N_STREAMS = 6
N_PAIRS = 20
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)


def _p_value(x_prev, y_prev, y_t, mode: str, rng) -> float:
    """Surrogate p-value for T(x -> y) under one of two null constructions.

    permutation: shuffle the source uniformly at random, destroying its temporal structure.
    timeshift:   circularly shift the source by a random offset, preserving its temporal
                 structure (and any trend) while breaking alignment with the target.
    """
    observed = _te_bits(x_prev, y_prev, y_t)
    n = x_prev.size
    sur = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        if mode == "permutation":
            src = rng.permutation(x_prev)
        else:
            # Avoid near-zero shifts, which leave the series almost aligned.
            shift = int(rng.integers(n // 10, n - n // 10))
            src = np.roll(x_prev, shift)
        sur[s] = _te_bits(src, y_prev, y_t)
    return float((np.sum(sur >= observed) + 1) / (N_SURROGATES + 1))


def _pgg_streams(seed: int, burn_in: int):
    """Learning-agent action streams from independent, non-interacting Public Goods runs."""
    out = []
    for k in range(N_STREAMS):
        game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
        roster = [
            QLearningAgent(name=f"Q{k}", n_states=game.n_states, n_actions=game.n_actions,
                           alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                           epsilon_decay=0.9995, seed=seed * 100 + 10 * k),
            AllD(f"D{k}"),
        ]
        rec = run_match(game, roster, rounds=ROUNDS, seed=seed * 100 + k)
        out.append(rec["actions"][burn_in:, 0])
    return out


def _congestion_streams(seed: int, burn_in: int):
    """Same, for the congestion game."""
    out = []
    for k in range(N_STREAMS):
        game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
        roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95,
                                 epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=(seed * 1000 + k) * 100 + i)
                  for i in range(4)]
        rec = run_match(game, roster, rounds=ROUNDS, seed=seed * 1000 + k)
        out.append(rec["actions"][burn_in:, 0])
    return out


def evaluate(streams, seed: int, mode: str) -> tuple[int, int]:
    """Count surrogate-significant pairs among post-hoc pairings of independent streams."""
    rng = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(len(streams)) for j in range(len(streams)) if i != j]
    rng.shuffle(pairs)
    pairs = pairs[:N_PAIRS]
    n_sig = 0
    for (i, j) in pairs:
        x, y = streams[i], streams[j]
        n = min(x.size, y.size)
        p = _p_value(x[:n - 1], y[:n - 1], y[1:n], mode, rng)
        if p < ALPHA:
            n_sig += 1
    return n_sig, len(pairs)


def main() -> None:
    conditions = [
        ("permutation_transient_included", "permutation", 0),
        ("timeshift_transient_included", "timeshift", 0),
        ("permutation_transient_excluded", "permutation", BURN_IN),
    ]
    results: dict[str, dict] = {}

    for game_name, builder in (("public_goods", _pgg_streams),
                               ("congestion", _congestion_streams)):
        for label, mode, burn_in in conditions:
            sig = pairs = 0
            for seed in SEEDS:
                streams = builder(seed, burn_in)
                s, p = evaluate(streams, seed, mode)
                sig += s
                pairs += p
            key = f"{game_name}::{label}"
            results[key] = {"n_significant": sig, "n_pairs": pairs,
                            "fraction": sig / pairs if pairs else 0.0}
            print(f"{key:52s} {sig:3d}/{pairs:3d} = {sig / pairs:.3f}", flush=True)
            # Each cell costs several minutes at 100 seeds, so persist as soon as it is known
            # rather than only at the end; an interrupted run then loses at most one cell.
            with open(OUT_DIR / "surrogate_comparison_partial.json", "w",
                      encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    summary = {
        "description": "Null-control false-positive rate by surrogate construction",
        "seeds": SEEDS, "alpha": ALPHA, "surrogates_per_pair": N_SURROGATES,
        "burn_in_round": BURN_IN, "results": results,
    }
    with open(OUT_DIR / "surrogate_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {OUT_DIR / 'surrogate_comparison_summary.json'}")


if __name__ == "__main__":
    main()
