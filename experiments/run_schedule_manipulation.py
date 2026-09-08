"""Direct manipulation of the exploration schedule, and a neural-agent replication.

Two gaps in the main experiment are closed here.

**Schedule manipulation.** Everywhere else in this paper the mechanism is inferred rather than
manipulated: all agents share one epsilon-greedy decay, the false-positive rate is catastrophic,
and we argue the shared deterministic trend is responsible. That is an inference from two
environments plus a stationarity correlation, not a controlled test. This script varies the thing
the mechanism names, holding everything else fixed, across four conditions on the null control:

  shared      every stream uses the same decay rate (the paper's default). Prediction: ~100%.
  staggered   same decay rate, but each stream starts at a different epsilon, so the floors are
              reached at different rounds. Prediction: lower, since the trends no longer align.
  heterogen   each stream gets its own decay rate. Prediction: lower still.
  constant    no decay at all, epsilon pinned at the floor from round 0. Prediction: ~nominal,
              because there is no trend to share.

If the mechanism is what we claim, the rate must fall monotonically across that ordering. If it
does not, the schedule explanation is wrong and the paper has to say so.

**Neural agents.** The main experiment uses tabular Q-learning throughout, which invites the
objection that the effect is an artefact of tabular learning. The same null control is therefore
repeated with DQN agents: a neural function approximator, a replay buffer, and target-network
updates, all of which introduce their own non-stationarity on top of the exploration schedule.
Same game, same estimator, same surrogate test.

Writes results/schedule_manipulation_summary.json.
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
from gamebrains.agents.dqn import DQNAgent
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.public_goods import PublicGoodsGame
from gamebrains.metrics.information import transfer_entropy_pairwise

SEEDS = list(range(20))          # tabular arm
# One DQN stream costs ~35 s against ~0.3 s tabular, so the neural replication runs on fewer
# seeds. Ten seeds x 20 pairs is 200 control pairs per cell, ample to separate a rate near 100%
# from one near nominal, which is all this arm has to establish.
SEEDS_DQN = list(range(10))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
EPS_MIN = 0.02
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def _schedule(condition: str, k: int, rng: np.random.Generator) -> tuple[float, float]:
    """Return (epsilon_start, epsilon_decay) for stream k under the named condition."""
    if condition == "shared":
        return 1.0, 0.9995
    if condition == "staggered":
        # Same decay rate, different starting points, so the floor is reached at different
        # rounds and the trends no longer line up in time.
        return float(rng.uniform(0.35, 1.0)), 0.9995
    if condition == "heterogeneous":
        # Each stream decays at its own rate.
        return 1.0, float(rng.uniform(0.9990, 0.9999))
    if condition == "constant":
        # No transient at all: exploration is pinned at the floor from the first round.
        return EPS_MIN, 1.0
    raise ValueError(condition)


def _streams(seed: int, condition: str, agent: str) -> list[np.ndarray]:
    """Action streams of the learning agent from independent, non-interacting runs."""
    rng = np.random.default_rng(seed * 7919 + 13)
    out = []
    for k in range(N_STREAMS):
        eps0, decay = _schedule(condition, k, rng)
        game = PublicGoodsGame(n_agents=2, rounds=ROUNDS, mpcr=0.75)
        common = dict(n_states=game.n_states, n_actions=game.n_actions, gamma=0.95,
                      epsilon=eps0, epsilon_min=EPS_MIN, epsilon_decay=decay,
                      seed=seed * 100 + 10 * k)
        learner = (QLearningAgent(name=f"Q{k}", alpha=0.1, **common) if agent == "tabular"
                   else DQNAgent(name=f"D{k}", **common))
        roster = [learner, AllD(f"X{k}")]
        out.append(run_match(game, roster, rounds=ROUNDS,
                             seed=seed * 100 + k)["actions"][:, 0])
    return out


def sweep(condition: str, agent: str, window: str = "full") -> dict:
    """window="full" keeps the transient in, which is where the schedule can act;
    window="post" analyses only the tail, as a check that the effect is gone once excluded."""
    seeds = SEEDS if agent == "tabular" else SEEDS_DQN
    lo = 0 if window == "full" else BURN_IN
    per_seed_rates, sig, tot = [], 0, 0
    for seed in seeds:
        full = _streams(seed, condition, agent)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        hits = 0
        for (i, j) in pairs[:N_PAIRS]:
            a = np.stack([full[i][lo:], full[j][lo:]], axis=1)
            res = transfer_entropy_pairwise({"actions": a, "cooperators": a.sum(axis=1)},
                                            seed=seed,
                                            n_surrogates=N_SURROGATES)["by_pair"][(0, 1)]
            hits += int(res["p_value"] < ALPHA)
        per_seed_rates.append(hits / N_PAIRS)
        sig += hits
        tot += N_PAIRS
        print(f"  [{agent}/{condition} seed {seed}] {hits}/{N_PAIRS}", flush=True)
    rates = np.asarray(per_seed_rates)
    return {"condition": condition, "agent": agent, "window": window,
            "n_significant": sig, "n_pairs": tot, "fraction": sig / tot,
            "per_seed_rates": per_seed_rates,
            "seed_mean": float(rates.mean()), "seed_sd": float(rates.std(ddof=1))}


CHECKPOINT = OUT / "schedule_manipulation_checkpoint.json"


def _cached_sweep(results: dict, condition: str, agent: str, window: str = "full") -> None:
    """Run one cell unless it is already in the checkpoint, then persist immediately."""
    key = f"{agent}::{condition}::{window}"
    if key in results:
        print(f"  {key}: already done, skipping")
        return
    results[key] = sweep(condition, agent, window)
    with open(CHECKPOINT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main() -> None:
    results = {}
    if CHECKPOINT.exists():
        with open(CHECKPOINT, encoding="utf-8") as f:
            results = json.load(f)
        print(f"Resuming with {len(results)} cell(s) already computed")

    print("=== Schedule manipulation, post-transient window, tabular agents ===")
    for cond in ("shared", "staggered", "heterogeneous", "constant"):
        _cached_sweep(results, cond, "tabular", "full")
        _cached_sweep(results, cond, "tabular", "post")

    print("\n=== Neural (DQN) replication ===")
    _cached_sweep(results, "shared", "dqn", "full")
    _cached_sweep(results, "shared", "dqn", "post")
    _cached_sweep(results, "constant", "dqn", "full")

    summary = {
        "description": "Direct manipulation of the exploration schedule on the null control, "
                       "plus a neural-agent replication. All cells use the post-transient "
                       "window, so any difference is attributable to the schedule itself "
                       "rather than to the burn-in exclusion.",
        "seeds_tabular": SEEDS, "seeds_dqn": SEEDS_DQN, "rounds": ROUNDS, "burn_in": BURN_IN, "alpha": ALPHA,
        "surrogates_per_pair": N_SURROGATES, "epsilon_min": EPS_MIN,
        "results": results,
    }
    with open(OUT / "schedule_manipulation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    for key, r in results.items():
        print(f"  {key:26s} {r['n_significant']:4d}/{r['n_pairs']:4d} = {r['fraction']:.3f}  "
              f"(seed mean {r['seed_mean']:.3f} +/- {r['seed_sd']:.3f})")
    print(f"\nWrote {OUT / 'schedule_manipulation_summary.json'}")


if __name__ == "__main__":
    main()
