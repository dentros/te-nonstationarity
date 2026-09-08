"""A null control inside a single run, which is where practitioners actually work.

Every calibration figure in the paper comes from pairs drawn across separate runs. That is what
makes the ground truth unimpeachable, and it is not the situation a practitioner is in: they have
one run, in which trend leakage and genuine mediation are present together. The paper's own
within-run roster cannot supply the matching control. Its learning agents are connected through
the public signal, so no pair among them has known-zero influence, and its constant-strategy
agents are unflaggable whatever the truth, since permuting a constant series returns that same
series and every surrogate reproduces the observed statistic.

The control needs an agent with three properties at once. It must ignore observations, so that
influence into it is zero by construction even though it sits in the same match. It must carry
enough entropy that the surrogate distribution does not collapse. And it must drift, because the
failure this paper is about needs a trend in both series and an agent with a flat marginal would
pass the test for the wrong reason.

GameBrains supplies the first two: `RandomAgent` acts from its own generator and never reads the
observation it is handed. It does not drift, so we subclass it here, in this file rather than in
the platform, and let its cooperation probability follow the same annealing schedule the
Q-learners' exploration follows. Nothing about the agent reads the game. The result is a pair of
series inside one match that carry the paper's own drift and cannot influence one another.

Three sets of directed pairs, all inside the same run:

  drifter -> drifter   both carry the schedule's trend, influence zero in both directions.
                       This is the within-run analogue of the cross-run null control.
  learner -> drifter   source drifts through learning, target through the schedule, influence
                       zero because the target never reads the signal.
  drifter -> learner   NOT a null: the learner observes the public signal, which the drifter's
                       action enters. Reported for contrast, not scored as an error.

Each pair is tested three ways: the ablation on the full series, transient exclusion, and the
within-block surrogate the paper recommends.

Writes results/within_run_control_summary.json, checkpointing each seed.

    py run_within_run_control.py            at most 25 more seeds
    py run_within_run_control.py --all      run to completion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as st
from statsmodels.stats.proportion import proportion_confint

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_GB = _HERE.parents[2] / "gametheoretic platform"
if str(_GB) not in sys.path:
    sys.path.insert(0, str(_GB))

from gamebrains.agents.classic import AllD, RandomAgent
from gamebrains.agents.qlearning import QLearningAgent
from gamebrains.engine.runner import run_match
from gamebrains.games.public_goods import PublicGoodsGame

from provenance import stamp
from run_conditional_te import _blocks, _conditional_te

SEEDS = list(range(100))
ROUNDS = 12000
BURN_IN = 8000
N_SURROGATES = 200
N_BLOCKS = 32
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
DECAY, P_FLOOR, P_START = 0.9995, 0.02, 0.50   # the exploration schedule, reused verbatim
N_DRIFTERS = 3
OUT = _HERE / "results" / "within_run_control_summary.json"
CKPT = _HERE / "results" / "within_run_control_checkpoint.jsonl"

ARMS = ("ablation", "excluded", "within_block")
GROUPS = ("drifter_to_drifter", "learner_to_drifter", "drifter_to_learner")


class ScheduledRandom(RandomAgent):
    """Cooperates with a probability that anneals on the exploration schedule, and reads nothing.

    `act` takes the observation and discards it, exactly as `RandomAgent` does; the only change is
    that the probability is a function of the round rather than a constant. So the series carries
    the same deterministic trend the learners carry, while the causal fact that nothing influences
    it is a property of the code rather than of an assumption about the game.
    """

    strategy = "ScheduledRandom"

    def __init__(self, name: str, seed: int = 0) -> None:
        super().__init__(name, p_cooperate=P_START, seed=seed)
        self.t = 0
        self.rule = "Concede with a probability annealing from 0.50 to 0.02, ignoring the game."

    def act(self, observation: int) -> int:
        self.p = P_FLOOR + (P_START - P_FLOOR) * (DECAY ** self.t)
        self.t += 1
        return super().act(observation)


def _roster(game, seed: int) -> list:
    labels, actions = game.state_labels(), game.action_names
    out = [QLearningAgent(name=f"Q{i}", n_states=game.n_states, n_actions=game.n_actions,
                          alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.02,
                          epsilon_decay=DECAY, seed=seed * 100 + i,
                          state_labels=labels, action_labels=actions)
           for i in range(2)]
    out += [ScheduledRandom(f"R{k}", seed=seed * 100 + 50 + k) for k in range(N_DRIFTERS)]
    out.append(AllD("D"))
    return out


def _p_value(x, y, *, blockwise: bool, rng) -> float:
    z = np.zeros(len(x), dtype=np.int64)
    observed = _conditional_te(x, y, z)
    if blockwise:
        b = _blocks(len(x), N_BLOCKS)
        order = np.argsort(b, kind="stable")
        bounds = np.searchsorted(b[order], np.arange(N_BLOCKS + 1))
        segs = [order[bounds[i]:bounds[i + 1]] for i in range(N_BLOCKS)]
        segs = [s for s in segs if len(s) > 1]
    null = np.empty(N_SURROGATES)
    y_s = y.copy()
    for s in range(N_SURROGATES):
        if blockwise:
            for seg in segs:
                y_s[seg] = y[rng.permutation(seg)]
            null[s] = _conditional_te(x, y_s, z)
        else:
            null[s] = _conditional_te(x, rng.permutation(y), z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def one_seed(seed: int) -> dict:
    game = PublicGoodsGame(n_agents=6, rounds=ROUNDS, mpcr=0.75)
    rec = run_match(game, _roster(game, seed), rounds=ROUNDS, seed=seed)
    acts = rec["actions"]                       # (rounds, agents), roster order

    learners = [0, 1]
    drifters = [2 + k for k in range(N_DRIFTERS)]
    pairs = {
        "drifter_to_drifter": [(i, j) for i in drifters for j in drifters if i != j],
        "learner_to_drifter": [(i, j) for i in learners for j in drifters],
        "drifter_to_learner": [(i, j) for i in drifters for j in learners],
    }

    hits = {g: {a: 0 for a in ARMS} for g in GROUPS}
    counts = {g: 0 for g in GROUPS}
    for g, ps in pairs.items():
        for (src, tgt) in ps:
            # T(src -> tgt): the target is x, the source is y, matching _conditional_te's signature
            x_full, y_full = acts[:, tgt], acts[:, src]
            x_tail, y_tail = x_full[BURN_IN:], y_full[BURN_IN:]
            key = seed * 977 + src * 31 + tgt
            trials = {
                "ablation": _p_value(x_full, y_full, blockwise=False,
                                     rng=np.random.default_rng(key)),
                "excluded": _p_value(x_tail, y_tail, blockwise=False,
                                     rng=np.random.default_rng(key)),
                "within_block": _p_value(x_full, y_full, blockwise=True,
                                         rng=np.random.default_rng(key)),
            }
            for a, p in trials.items():
                if p < ALPHA:
                    hits[g][a] += 1
            counts[g] += 1

    ent = {"drifter_bits": float(_entropy(acts[:, drifters[0]])),
           "learner_bits": float(_entropy(acts[:, learners[0]])),
           "alld_bits": float(_entropy(acts[:, 5]))}
    return {"hits": hits, "counts": counts, "entropy": ent}


def _entropy(v: np.ndarray) -> float:
    p = float(v.mean())
    if p <= 0 or p >= 1:
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=25)
    args = ap.parse_args()

    have = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have[r["seed"]] = r["result"]

    todo = [s for s in SEEDS if s not in have]
    print(f"  {len(have)}/{len(SEEDS)} seeds done, {len(todo)} to go")
    CKPT.parent.mkdir(exist_ok=True)

    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        res = one_seed(seed)
        have[seed] = res
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "result": res}) + "\n")
        h = res["hits"]["drifter_to_drifter"]
        print(f"  [seed {seed:3d}] d->d abl:{h['ablation']:2d} exc:{h['excluded']:2d} "
              f"blk:{h['within_block']:2d} /{res['counts']['drifter_to_drifter']}   ({n})",
              flush=True)

    if [s for s in SEEDS if s not in have]:
        print(f"\n  {len([s for s in SEEDS if s not in have])} seeds left; run again.")
        return

    results = {}
    for g in GROUPS:
        n = sum(have[s]["counts"][g] for s in SEEDS)
        results[g] = {"n_pairs": n, "null_by_construction": g != "drifter_to_learner"}
        for a in ARMS:
            k = sum(have[s]["hits"][g][a] for s in SEEDS)
            lo, hi = proportion_confint(k, n, method="wilson")
            results[g][a] = {"n_significant": k, "n_pairs": n, "fraction": k / n,
                             "wilson_95": [lo, hi],
                             "binom_p_vs_realized_size": st.binomtest(k, n,
                                                                     REALIZED_SIZE).pvalue}
    ent = {k: float(np.mean([have[s]["entropy"][k] for s in SEEDS]))
           for k in have[SEEDS[0]]["entropy"]}

    payload = {
        "description": "Null control inside a single run. Drifting agents that never read the "
                       "observation cannot be influenced, so directed pairs into them are zero "
                       "by construction while both series carry the schedule's trend.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN,
        "n_blocks": N_BLOCKS, "surrogates_per_pair": N_SURROGATES,
        "realized_test_size": REALIZED_SIZE, "mean_marginal_entropy_bits": ent,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Within-run null control, 100 seeds ===")
    print(f"  mean marginal entropy: drifter {ent['drifter_bits']:.3f} bits, "
          f"learner {ent['learner_bits']:.3f}, AllD {ent['alld_bits']:.3f}")
    print(f"\n  {'group':22s} {'pairs':>6s} {'ablation':>12s} {'excluded':>12s}"
          f" {'within-block':>13s}")
    for g in GROUPS:
        r = results[g]
        tag = "" if r["null_by_construction"] else "   (not a null)"
        print(f"  {g:22s} {r['n_pairs']:6d}" +
              "".join(f" {100 * r[a]['fraction']:11.2f}%" for a in ARMS) + tag)
    print("\n  p against the realized test size, null groups only:")
    for g in GROUPS:
        if not results[g]["null_by_construction"]:
            continue
        print(f"    {g:22s} " + "  ".join(
            f"{a}={results[g][a]['binom_p_vs_realized_size']:.3g}" for a in ARMS))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
