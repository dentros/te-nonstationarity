"""
Length-matched ablation: is the failure caused by the transient, or merely by more data?

The main ablation compares a 12,000-round window (transient included) against a 4,000-round
window (transient excluded). Those differ in two ways at once, and a permutation test gains
power with sample size, so an obvious alternative explanation for the 100% false-positive rate
is simply that the ablation had three times as many samples.

This script removes that confound. It compares three windows of the *same* length (4,000
rounds) on the same runs:

  early    rounds 0 to 4,000        transient, epsilon decaying from 1.00 to 0.14
  middle   rounds 4,000 to 8,000    transient, epsilon decaying from 0.14 to 0.02
  late     rounds 8,000 to 12,000   post-transient, epsilon at its 0.02 floor

If sample size were driving the result, all three would behave alike. If the transient is
driving it, the false-positive rate should fall as the window moves later.

Writes results/length_matched_summary.json.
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
from gamebrains.metrics.information import transfer_entropy_pairwise

SEEDS = list(range(100))
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
WINDOWS = {"early": (0, 4000), "middle": (4000, 8000), "late": (8000, 12000)}
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def _streams(seed: int) -> list[np.ndarray]:
    """Full-length action streams of the learning agent from independent, non-interacting runs."""
    out = []
    for k in range(N_STREAMS):
        game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
        roster = [
            QLearningAgent(name=f"Q{k}", n_states=game.n_states, n_actions=game.n_actions,
                           alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                           epsilon_decay=0.9995, seed=seed * 100 + 10 * k),
            AllD(f"D{k}"),
        ]
        out.append(run_match(game, roster, rounds=ROUNDS, seed=seed * 100 + k)["actions"][:, 0])
    return out


def _congestion_streams(seed: int) -> list[np.ndarray]:
    """Same, for the congestion game: full-length streams of one learner per independent run."""
    out = []
    for k in range(N_STREAMS):
        game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
        roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states,
                                 n_actions=game.n_actions, alpha=0.1, gamma=0.95,
                                 epsilon=1.0, epsilon_min=0.02, epsilon_decay=0.9995,
                                 seed=(seed * 1000 + k) * 100 + i)
                  for i in range(4)]
        out.append(run_match(game, roster, rounds=ROUNDS, seed=seed * 1000 + k)["actions"][:, 0])
    return out


def sweep(builder, label: str) -> dict:
    counts = {w: [0, 0] for w in WINDOWS}          # [n_significant, n_pairs]
    # Per-pair outcomes, keyed by (seed, i, j), each a dict window -> 0/1. The same pair is
    # measured in all three windows, so the three outcomes are repeated measures on one unit;
    # keeping them aligned is what allows a Cochran Q test rather than a chi-square that would
    # treat them as independent.
    per_pair: list[dict] = []
    for seed in SEEDS:
        full = builder(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        pairs = pairs[:N_PAIRS]
        for (i, j) in pairs:
            row = {"seed": seed, "i": i, "j": j}
            for wname, (lo, hi) in WINDOWS.items():
                a = np.stack([full[i][lo:hi], full[j][lo:hi]], axis=1)
                res = transfer_entropy_pairwise({"actions": a, "cooperators": a.sum(axis=1)},
                                                seed=seed,
                                                n_surrogates=N_SURROGATES)["by_pair"][(0, 1)]
                hit = int(res["p_value"] < ALPHA)
                row[wname] = hit
                counts[wname][1] += 1
                counts[wname][0] += hit
            per_pair.append(row)
        print(f"[{label} seed {seed}] " + "  ".join(
            f"{w}: {counts[w][0]}/{counts[w][1]}" for w in WINDOWS))
    out = {w: {"range": list(WINDOWS[w]), "n_significant": counts[w][0],
               "n_pairs": counts[w][1],
               "fraction": counts[w][0] / counts[w][1] if counts[w][1] else 0.0}
           for w in WINDOWS}
    out["per_pair"] = per_pair
    # Seed-level rates: one value per seed per window, the coarser unit of replication.
    out["per_seed_rates"] = {
        w: [float(np.mean([r[w] for r in per_pair if r["seed"] == sd])) for sd in SEEDS]
        for w in WINDOWS}
    return out


def main() -> None:
    pgg = sweep(_streams, "public_goods")
    cong = sweep(_congestion_streams, "congestion")

    summary = {
        "description": "Null-control false-positive rate across equal-length windows (4,000 "
                       "rounds each) of the same runs, isolating the transient from sample size",
        "seeds": SEEDS, "window_length": 4000, "alpha": ALPHA,
        "surrogates_per_pair": N_SURROGATES,
        "public_goods": pgg, "congestion": cong,
    }
    with open(OUT / "length_matched_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Equal-length windows (4,000 rounds each), pooled over seeds ===")
    for label, res in (("public_goods", pgg), ("congestion", cong)):
        print(f"  {label}")
        for w in WINDOWS:
            d = res[w]
            print(f"    {w:7s} rounds {WINDOWS[w][0]:>5}-{WINDOWS[w][1]:<5}  "
                  f"{d['n_significant']:3d}/{d['n_pairs']:3d} = {d['fraction']:.3f}")
    print(f"\nWrote {OUT / 'length_matched_summary.json'}")


if __name__ == "__main__":
    main()
