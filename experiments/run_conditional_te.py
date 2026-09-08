"""Does conditioning on the known driver fix the false positives?

The paper's negative result is that no surrogate construction we tried rescues an analysis run
over a training transient, and it leaves the construction of a trend-aware null model as an open
problem. That framing overlooks a cheaper move available whenever the drift has a known source.

Both series drift because exploration anneals on a schedule the experimenter chose. The schedule
is deterministic and known in closed form, so the drift is not a latent confounder at all: it is
an observed one. The textbook response to an observed common driver is not to redesign the null
model but to condition on the driver, which for transfer entropy means adding it to the
conditioning set:

    T(Y -> X | Z) = I(X_{t+1} ; Y_t | X_t, Z_t)

with Z_t a discretization of training time. Within a block of time the exploration rate is
approximately constant, so any dependence that survives conditioning cannot be explained by both
series drifting together.

This script measures the null-control false-positive rate of that conditional statistic on the
full, untrimmed series, where the unconditional statistic reaches 100%. It sweeps the number of
blocks, since the choice trades bias against variance: too few blocks leave drift inside each
block, too many leave too few samples per cell for the plug-in estimator.

Writes results/conditional_te_summary.json.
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
from gamebrains.games.public_goods import PublicGoodsGame

SEEDS = list(range(10))   # 200 control pairs per cell, ample to separate 100% from nominal
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
BLOCK_COUNTS = (1, 2, 4, 8, 16, 32)      # 1 block is the unconditional statistic
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def _entropy_mm(counts: np.ndarray) -> float:
    """Plug-in entropy in bits with the Miller-Madow correction, as used throughout the paper."""
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts[counts > 0] / n
    h = -np.sum(p * np.log2(p))
    return h + (np.count_nonzero(counts) - 1) / (2 * n * np.log(2))


def _conditional_te(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """T(Y -> X | Z) = H(X'|X,Z) - H(X'|X,Y,Z) at lag 1, for binary x and y.

    Both conditional entropies are formed from joint counts, so the Miller-Madow correction is
    applied to each joint table rather than to the conditional directly.
    """
    x_next, x_prev, y_prev, z_prev = x[1:], x[:-1], y[:-1], z[:-1]
    nz = int(z.max()) + 1

    def joint(*cols) -> np.ndarray:
        """Counts of the joint table, each column given as (values, cardinality)."""
        idx = np.zeros(len(cols[0][0]), dtype=np.int64)
        size = 1
        for values, card in cols:
            idx += values.astype(np.int64) * size
            size *= card
        return np.bincount(idx, minlength=size)

    h_xz = _entropy_mm(joint((x_prev, 2), (z_prev, nz)))
    h_xxz = _entropy_mm(joint((x_next, 2), (x_prev, 2), (z_prev, nz)))
    h_xyz = _entropy_mm(joint((x_prev, 2), (y_prev, 2), (z_prev, nz)))
    h_xxyz = _entropy_mm(joint((x_next, 2), (x_prev, 2), (y_prev, 2), (z_prev, nz)))
    # H(X'|X,Z) - H(X'|X,Y,Z)
    return (h_xxz - h_xz) - (h_xxyz - h_xyz)


def _blocks(n: int, n_blocks: int) -> np.ndarray:
    """Contiguous equal-width time blocks, the discretization of training time."""
    return np.minimum((np.arange(n) * n_blocks) // n, n_blocks - 1).astype(np.int64)


def _p_value(x: np.ndarray, y: np.ndarray, z: np.ndarray, rng) -> float:
    """Surrogate p-value. The source is permuted *within* each block, so the surrogate keeps the
    block structure and destroys only the within-block source-target correspondence. Permuting
    across blocks would reintroduce exactly the drift the conditioning removes."""
    observed = _conditional_te(x, y, z)
    order = np.argsort(z, kind="stable")
    boundaries = np.searchsorted(z[order], np.arange(int(z.max()) + 2))
    null = np.empty(N_SURROGATES)
    y_s = y.copy()
    for s in range(N_SURROGATES):
        for b in range(len(boundaries) - 1):
            seg = order[boundaries[b]:boundaries[b + 1]]
            if len(seg) > 1:
                y_s[seg] = y[rng.permutation(seg)]
        null[s] = _conditional_te(x, y_s, z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def _streams(seed: int) -> list[np.ndarray]:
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


def main() -> None:
    # Seeds outer, block counts inner, so each seed's trajectories are generated once and
    # reused across the whole sweep rather than regenerated per cell.
    hits = {nb: [] for nb in BLOCK_COUNTS}
    zs = {nb: _blocks(ROUNDS, nb) for nb in BLOCK_COUNTS}
    for seed in SEEDS:
        full = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        pairs = pairs[:N_PAIRS]
        for nb in BLOCK_COUNTS:
            k = 0
            for (i, j) in pairs:
                p = _p_value(full[i], full[j], zs[nb],
                             np.random.default_rng(seed * 977 + i * 31 + j))
                k += int(p < ALPHA)
            hits[nb].append(k / N_PAIRS)
        print(f"  [seed {seed}] " + "  ".join(
            f"{nb}:{hits[nb][-1]:.2f}" for nb in BLOCK_COUNTS), flush=True)

    results = {}
    for nb in BLOCK_COUNTS:
        rates = np.asarray(hits[nb])
        results[str(nb)] = {
            "n_blocks": nb, "rounds_per_block": ROUNDS // nb,
            "n_significant": int(rates.sum() * N_PAIRS),
            "n_pairs": len(SEEDS) * N_PAIRS, "fraction": float(rates.mean()),
            "seed_mean": float(rates.mean()), "seed_sd": float(rates.std(ddof=1)),
            "per_seed_rates": rates.tolist(),
        }
    with open(OUT / "conditional_te_summary.json", "w", encoding="utf-8") as f:
        json.dump({"description": "Null-control false-positive rate of block-conditioned "
                                  "transfer entropy on the full, untrimmed series. One block "
                                  "is the unconditional statistic.",
                   "seeds": SEEDS, "rounds": ROUNDS, "alpha": ALPHA,
                   "surrogates_per_pair": N_SURROGATES, "results": results}, f, indent=2)

    print("\n=== Block-conditioned TE, full series, null control ===")
    for nb in BLOCK_COUNTS:
        r = results[str(nb)]
        print(f"  {nb:3d} blocks ({r['rounds_per_block']:5d} rounds each)  "
              f"{r['n_significant']:4d}/{r['n_pairs']:4d} = {r['fraction']:.3f}")
    print(f"\nWrote {OUT / 'conditional_te_summary.json'}")


if __name__ == "__main__":
    main()
