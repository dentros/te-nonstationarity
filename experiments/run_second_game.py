"""
Generalization arm: does the transfer-entropy failure mode replicate in a different game?

The mechanism identified in the main experiment is not a property of the Public Goods Game. It
is a property of the training schedule: independently trained agents that share an
epsilon-greedy decay carry the same deterministic trend, and a permutation surrogate cannot
remove it. If that diagnosis is right, the effect must reappear in any game played by agents on
that schedule, and its size should not depend on the payoff structure.

This script tests the prediction on a structurally different game from the same platform: the
congestion / Honey-Jar game, an episodic coordination race in which agents advance along a
corridor and payoff depends on how many arrive together. It is a coordination problem rather
than a social dilemma, its state space is an encoded board position rather than a cooperator
count, and episodes terminate on arrival rather than running as one continuous sequence. What it
shares with the main experiment is only the thing the diagnosis says matters: binary actions and
an epsilon-greedy schedule.

Writes results/second_game_summary.json.

Run with the GameBrains venv interpreter:
    "<gametheoretic platform>/gamebrains/.venv/Scripts/python.exe" run_second_game.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.congestion import CongestionGame
from gamebrains.metrics.information import transfer_entropy_pairwise

SEEDS = list(range(100))
ROUNDS = 12000
BURN_IN = 8000
N_AGENTS = 4
N_SURROGATES = 200
ALPHA = 0.05
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)


def _stats(values) -> dict:
    arr = np.asarray(list(values), dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def run_congestion_roster(seed: int, n_agents: int = N_AGENTS, rounds: int = ROUNDS):
    """One congestion match with `n_agents` independently seeded Q-learners on the same
    epsilon-greedy schedule as the main experiment."""
    game = CongestionGame(n_agents=n_agents, num_positions=3, memory_episodes=0)
    roster = [
        QLearningAgent(name=f"Q{i}", n_states=game.n_states, n_actions=game.n_actions,
                       alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                       epsilon_decay=0.9995, seed=seed * 100 + i)
        for i in range(n_agents)
    ]
    return run_match(game, roster, rounds=rounds, seed=seed)


def evaluate(seed: int, burn_in: int) -> dict:
    """Real roster and null control for one seed, at one burn-in setting."""
    rec = run_congestion_roster(seed)
    actions = rec["actions"][burn_in:]
    real = transfer_entropy_pairwise({"actions": actions,
                                      "cooperators": actions.sum(axis=1)},
                                     seed=seed, n_surrogates=N_SURROGATES)

    # Null control: agent 0's stream from independent runs, paired post hoc. These agents never
    # shared a game, so any significant link is a false positive by construction.
    streams = [run_congestion_roster(seed * 1000 + k)["actions"][burn_in:, 0] for k in range(6)]
    rng = np.random.default_rng(seed + 9999)
    pairs = [(i, j) for i in range(len(streams)) for j in range(len(streams)) if i != j]
    rng.shuffle(pairs)
    pairs = pairs[:20]

    n_sig = 0
    bits = []
    for (i, j) in pairs:
        fake = np.stack([streams[i], streams[j]], axis=1)
        res = transfer_entropy_pairwise({"actions": fake, "cooperators": fake.sum(axis=1)},
                                        seed=seed, n_surrogates=N_SURROGATES)["by_pair"][(0, 1)]
        bits.append(res["bits"])
        if res["p_value"] < ALPHA:
            n_sig += 1

    return {
        "real_n_significant": real["n_significant_pairs"],
        "real_n_pairs": real["n_pairs"],
        "real_fraction": (real["n_significant_pairs"] / real["n_pairs"]
                          if real["n_pairs"] else 0.0),
        "control_n_significant": n_sig,
        "control_n_pairs": len(pairs),
        "control_fraction": n_sig / len(pairs) if pairs else 0.0,
        "control_mean_bits": float(np.mean(bits)) if bits else 0.0,
    }


def main() -> None:
    per_seed = []
    for seed in SEEDS:
        print(f"[seed {seed}] congestion game, recommended procedure (burn-in excluded)...")
        bi = evaluate(seed, burn_in=BURN_IN)
        print(f"           real {bi['real_n_significant']}/{bi['real_n_pairs']}, "
              f"control {bi['control_n_significant']}/{bi['control_n_pairs']}")
        print(f"[seed {seed}] congestion game, ablation (burn-in included)...")
        nb = evaluate(seed, burn_in=0)
        print(f"           real {nb['real_n_significant']}/{nb['real_n_pairs']}, "
              f"control {nb['control_n_significant']}/{nb['control_n_pairs']}")
        per_seed.append({"seed": seed, "burnin": bi, "noburnin": nb})

    summary = {
        "game": "congestion (Honey-Jar): episodic coordination race, binary Stay/Move actions",
        "seeds": SEEDS,
        "protocol": {"rounds": ROUNDS, "burn_in_round": BURN_IN, "n_agents": N_AGENTS,
                     "surrogates_per_pair": N_SURROGATES, "alpha": ALPHA},
        "burnin_real_fraction": _stats(r["burnin"]["real_fraction"] for r in per_seed),
        "burnin_control_fraction": _stats(r["burnin"]["control_fraction"] for r in per_seed),
        "noburnin_real_fraction": _stats(r["noburnin"]["real_fraction"] for r in per_seed),
        "noburnin_control_fraction": _stats(r["noburnin"]["control_fraction"] for r in per_seed),
        "burnin_control_pooled": {
            "n_significant": sum(r["burnin"]["control_n_significant"] for r in per_seed),
            "n_pairs": sum(r["burnin"]["control_n_pairs"] for r in per_seed)},
        "noburnin_control_pooled": {
            "n_significant": sum(r["noburnin"]["control_n_significant"] for r in per_seed),
            "n_pairs": sum(r["noburnin"]["control_n_pairs"] for r in per_seed)},
        "per_seed": per_seed,
    }
    for k in ("burnin_control_pooled", "noburnin_control_pooled"):
        d = summary[k]
        d["fraction"] = d["n_significant"] / d["n_pairs"] if d["n_pairs"] else 0.0

    with open(OUT_DIR / "second_game_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Congestion game, across seeds {SEEDS} ===")
    br, bc = summary["burnin_real_fraction"], summary["burnin_control_fraction"]
    nr, nc = summary["noburnin_real_fraction"], summary["noburnin_control_fraction"]
    print(f"  burn-in excluded  real / control : {br['mean']:.3f} / {bc['mean']:.3f}")
    print(f"  ablation          real / control : {nr['mean']:.3f} / {nc['mean']:.3f}")
    print(f"  control pooled  burn-in  : {summary['burnin_control_pooled']['n_significant']}"
          f"/{summary['burnin_control_pooled']['n_pairs']} = "
          f"{summary['burnin_control_pooled']['fraction']:.4f}")
    print(f"  control pooled  ablation : {summary['noburnin_control_pooled']['n_significant']}"
          f"/{summary['noburnin_control_pooled']['n_pairs']} = "
          f"{summary['noburnin_control_pooled']['fraction']:.4f}")
    print(f"\nWrote {OUT_DIR / 'second_game_summary.json'}")


if __name__ == "__main__":
    main()
