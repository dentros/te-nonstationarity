"""Is the congestion residual episode structure rather than unidentified coordination dynamics?

The paper attributes the residual false-positive rate in the coordination game to something in
the coordination dynamics it does not identify, and says isolating it would need frozen-policy
trajectories. A reviewer proposed a cheaper candidate that the design makes plausible and that
existing data can test.

The congestion game is episodic and an episode ends the moment any agent reaches the corridor
end. Twelve thousand rounds are concatenated into one series. If episodes shorten as agents get
better at racing, the concatenated series carries a trend sourced from task dynamics rather than
from exploration, and unlike the epsilon anneal that trend does not stop at round 8,000. The
schedule manipulation already established that alignment is irrelevant and only a monotone trend
in both marginals is needed, so pairs drawn from different runs are not protected.

The account predicts what is observed: KPSS failing on 43.2% of post-transient congestion series,
a seed-dependent residual, a fifteen-fold larger across-seed spread in the congestion marginal,
and the failure of training-time conditioning, whose conditioning set does not describe this
driver.

Three tests, in increasing cost:

  1. Does episode length trend over a run, and does the trend survive the transient cutoff?
  2. Does the per-seed strength of that trend predict the per-seed false-positive rate?
  3. Does conditioning on within-episode index, instead of on training time, reduce the rate?

The third is the one that would convert the paper's open question into a mechanism.

Writes results/episode_hypothesis_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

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
from run_conditional_te import _conditional_te, _p_value

SEEDS = list(range(10))
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
ALPHA = 0.05
OUT = _HERE / "results"
OUT.mkdir(exist_ok=True)


def _run(seed: int, k: int) -> dict:
    """One congestion run, returning the learner's actions and the episode record."""
    game = CongestionGame(n_agents=4, num_positions=3, memory_episodes=0)
    roster = [QLearningAgent(name=f"Q{i}", n_states=game.n_states, n_actions=game.n_actions,
                             alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                             epsilon_decay=0.9995, seed=(seed * 1000 + k) * 100 + i)
              for i in range(4)]
    return run_match(game, roster, rounds=ROUNDS, seed=seed * 1000 + k)


def _episode_index(rec: dict, n_rounds: int) -> np.ndarray:
    """Round-by-round position within its episode, reconstructed from episode lengths."""
    idx = np.zeros(n_rounds, dtype=np.int64)
    t = 0
    for ep in rec.get("episodes", []):
        length = int(ep.get("rounds", ep.get("length", 0)) or 0)
        for j in range(length):
            if t >= n_rounds:
                return idx
            idx[t] = j
            t += 1
    return idx


def _lengths_and_starts(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    lens, starts, t = [], [], 0
    for ep in rec.get("episodes", []):
        length = int(ep.get("rounds", ep.get("length", 0)) or 0)
        if length <= 0:
            continue
        lens.append(length)
        starts.append(t)
        t += length
    return np.asarray(lens), np.asarray(starts)


def main() -> None:
    per_seed = []
    print("=== Test 1 and 2: does episode length trend, and does the trend predict the rate? ===")

    for seed in SEEDS:
        recs = [_run(seed, k) for k in range(N_STREAMS)]
        streams = [r["actions"][:, 0] for r in recs]

        rhos_full, rhos_post = [], []
        for r in recs:
            lens, starts = _lengths_and_starts(r)
            if len(lens) < 10:
                continue
            rhos_full.append(stats.spearmanr(starts, lens).statistic)
            m = starts >= BURN_IN
            if m.sum() >= 10:
                rhos_post.append(stats.spearmanr(starts[m], lens[m]).statistic)

        # Post-transient false-positive rate on the same runs.
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        hits = 0
        for (i, j) in pairs[:N_PAIRS]:
            x, y = streams[i][BURN_IN:], streams[j][BURN_IN:]
            z = np.zeros(len(x), dtype=np.int64)
            if _p_value(x, y, z, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
                hits += 1

        row = {"seed": seed,
               "median_episode_length": float(np.median(np.concatenate(
                   [_lengths_and_starts(r)[0] for r in recs]))),
               "trend_full": float(np.mean(rhos_full)) if rhos_full else float("nan"),
               "trend_post": float(np.mean(rhos_post)) if rhos_post else float("nan"),
               "fpr_post": hits / N_PAIRS}
        per_seed.append(row)
        print(f"  [seed {seed}] median ep len {row['median_episode_length']:.1f}  "
              f"trend full {row['trend_full']:+.3f}  post {row['trend_post']:+.3f}  "
              f"FPR {row['fpr_post']:.2f}", flush=True)

    tf = np.array([r["trend_full"] for r in per_seed])
    tp = np.array([r["trend_post"] for r in per_seed])
    fp = np.array([r["fpr_post"] for r in per_seed])
    ok = ~np.isnan(tp)

    out = {"description": "Episode structure as a candidate source of the congestion residual.",
           "provenance": stamp(), "seeds": SEEDS, "burn_in": BURN_IN, "per_seed": per_seed}

    print("\n=== summary ===")
    print(f"  mean within-run trend in episode length, full series : {np.nanmean(tf):+.3f}")
    print(f"  mean within-run trend, post-transient window         : {np.nanmean(tp):+.3f}")
    if ok.sum() >= 4 and len(set(fp[ok])) > 1:
        r = stats.spearmanr(tp[ok], fp[ok])
        out["trend_vs_fpr"] = {"spearman_rho": float(r.statistic), "p": float(r.pvalue),
                               "n": int(ok.sum())}
        print(f"  post-transient trend vs seed FPR: rho = {r.statistic:+.3f}, "
              f"p = {r.pvalue:.3f}, n = {int(ok.sum())}")
    out["trend_full_mean"] = float(np.nanmean(tf))
    out["trend_post_mean"] = float(np.nanmean(tp))

    (OUT / "episode_hypothesis_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT / 'episode_hypothesis_summary.json'}")


if __name__ == "__main__":
    main()
