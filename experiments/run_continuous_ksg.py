"""Does the failure survive continuous actions and a kNN estimator?

Everything else in this paper uses binary actions and a discrete plug-in estimator, which leaves
open whether the inflation is a property of discretization. This arm changes both at once.

**Environment.** A continuous-action public goods game. Each of two agents contributes
c in [0, 1]; the payoff to agent i is mpcr * sum(c) - c_i, so the individually optimal
contribution is zero whatever the other agent does. Each agent holds a scalar policy mean mu,
acts by sampling N(mu, sigma) clipped to [0, 1], and updates mu by a REINFORCE-style step on the
observed payoff. Exploration anneals through sigma rather than through epsilon, so the mechanism
under test is present in a form that has nothing to do with discrete action selection.

**Estimator.** Transfer entropy as a conditional mutual information,
T(Y -> X) = I(X_{t+1}; Y_t | X_t), estimated with the Kraskov-Stoegbauer-Grassberger kNN
scheme in its conditional form,

    I(X;Y|Z) = psi(k) - < psi(n_xz + 1) + psi(n_yz + 1) - psi(n_z + 1) >,

with neighbours taken under the max norm in the joint space. No binning anywhere.

**Design.** The same null control as the rest of the paper: pairs drawn from independent,
non-interacting runs, so the true value is zero by construction. Full series against
post-transient window, and the block-conditioned variant of Section VIII on the full series.

Writes results/continuous_ksg_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

# The kNN estimator with surrogates is far costlier than the discrete one, so this arm is sized
# to resolve a large effect rather than a small one: 60 control pairs per cell separates a rate
# near 100% from one near nominal with ample margin, which is all it has to do.
SEEDS = list(range(10))
ROUNDS = 4500
BURN_IN = 3000
N_STREAMS = 6
N_PAIRS = 4
N_SURROGATES = 100
K_NEIGHBOURS = 4
N_BLOCKS = 16
ALPHA = 0.05
# Runs are shorter here than in the discrete arms because the kNN estimator is costlier, so
# the anneal is steepened to match: sigma reaches its floor at round
# ln(0.02/0.40)/ln(0.999) = 2995, leaving a 1500-round post-transient window, the same
# two-thirds/one-third split used throughout the paper.
SIGMA0, SIGMA_MIN, SIGMA_DECAY = 0.40, 0.02, 0.999
LR, MPCR = 0.02, 0.75
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def continuous_pgg(seed: int, rounds: int = ROUNDS) -> np.ndarray:
    """One run of the continuous public goods game; returns the first agent's contributions."""
    rng = np.random.default_rng(seed)
    mu = np.array([0.5, 0.5])
    sigma = SIGMA0
    out = np.empty(rounds)
    for t in range(rounds):
        a = np.clip(rng.normal(mu, sigma), 0.0, 1.0)
        payoff = MPCR * a.sum() - a
        # REINFORCE on a Gaussian policy: d/dmu log N(a; mu, sigma) = (a - mu) / sigma^2
        mu = np.clip(mu + LR * payoff * (a - mu) / (sigma ** 2), 0.0, 1.0)
        sigma = max(SIGMA_MIN, sigma * SIGMA_DECAY)
        out[t] = a[0]
    return out


def _cmi_ksg(x: np.ndarray, y: np.ndarray, z: np.ndarray, k: int = K_NEIGHBOURS) -> float:
    """I(X;Y|Z) by the conditional KSG estimator, max norm, in nats then converted to bits."""
    pts = np.column_stack([x, y, z]).astype(float)
    # A little jitter breaks ties, which the kNN scheme assumes away.
    pts += 1e-10 * np.random.default_rng(0).standard_normal(pts.shape)
    n = len(pts)
    eps = cKDTree(pts).query(pts, k=k + 1, p=np.inf)[0][:, k]

    def count(cols) -> np.ndarray:
        # return_length avoids materializing the neighbour lists, which dominates the cost.
        tree = cKDTree(pts[:, cols])
        return tree.query_ball_point(pts[:, cols], eps - 1e-12, p=np.inf,
                                     return_length=True) - 1

    n_xz, n_yz, n_z = count([0, 2]), count([1, 2]), count([2])
    val = (digamma(k) - np.mean(digamma(n_xz + 1) + digamma(n_yz + 1) - digamma(n_z + 1)))
    return float(max(val, 0.0) / np.log(2))


def te_ksg(x: np.ndarray, y: np.ndarray) -> float:
    """T(Y -> X) = I(X_{t+1}; Y_t | X_t) at lag 1."""
    return _cmi_ksg(x[1:], y[:-1], x[:-1])


def te_ksg_blocked(x: np.ndarray, y: np.ndarray, n_blocks: int = N_BLOCKS) -> float:
    """Block-conditioned version: the block index joins the conditioning set."""
    b = np.minimum((np.arange(len(x)) * n_blocks) // len(x), n_blocks - 1).astype(float)
    return _cmi_ksg(x[1:], y[:-1], x[:-1] + 10.0 * b[:-1])


def _p_value(stat, x, y, rng, blocked=False) -> float:
    observed = stat(x, y)
    n_blocks = N_BLOCKS if blocked else 1
    idx = np.minimum((np.arange(len(y)) * n_blocks) // len(y), n_blocks - 1)
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        y_s = y.copy()
        for b in range(n_blocks):
            m = np.flatnonzero(idx == b)
            y_s[m] = y[rng.permutation(m)]
        null[s] = stat(x, y_s)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def sweep(label: str, stat, lo: int, blocked: bool) -> dict:
    sig = tot = 0
    per_seed = []
    for seed in SEEDS:
        streams = [continuous_pgg(seed * 100 + k) for k in range(N_STREAMS)]
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        hits = 0
        for (i, j) in pairs[:N_PAIRS]:
            p = _p_value(stat, streams[i][lo:], streams[j][lo:],
                         np.random.default_rng(seed * 977 + i * 31 + j), blocked)
            hits += int(p < ALPHA)
        per_seed.append(hits / N_PAIRS)
        sig += hits
        tot += N_PAIRS
        print(f"  [{label} seed {seed}] {hits}/{N_PAIRS}", flush=True)
    r = np.asarray(per_seed)
    return {"label": label, "n_significant": sig, "n_pairs": tot, "fraction": sig / tot,
            "seed_mean": float(r.mean()), "seed_sd": float(r.std(ddof=1)),
            "per_seed_rates": per_seed}


def main() -> None:
    results = {
        "full_unconditional": sweep("full", te_ksg, 0, False),
        "post_transient": sweep("post", te_ksg, BURN_IN, False),
        "full_blocked": sweep("blocked", te_ksg_blocked, 0, True),
        # The construction the paper recommends: the ordinary unconditional statistic tested
        # against within-block permutations. It was missing here, so the paper said "neither
        # remedy settles the continuous case" while never having run the remedy it recommends.
        # The machinery was already present; only the call was absent.
        "full_within_block": sweep("within-blk", te_ksg, 0, True),
    }
    with open(OUT / "continuous_ksg_summary.json", "w", encoding="utf-8") as f:
        json.dump({"description": "Continuous-action public goods game with a KSG kNN estimator. "
                                  "Null control, so the true value is zero by construction.",
                   "seeds": SEEDS, "rounds": ROUNDS, "burn_in": BURN_IN, "alpha": ALPHA,
                   "k_neighbours": K_NEIGHBOURS, "n_blocks": N_BLOCKS,
                   "surrogates_per_pair": N_SURROGATES, "results": results}, f, indent=2)
    print("\n=== Continuous actions, KSG estimator, null control ===")
    for r in results.values():
        print(f"  {r['label']:9s} {r['n_significant']:4d}/{r['n_pairs']:4d} = "
              f"{r['fraction']:.3f}")
    print(f"\nWrote {OUT / 'continuous_ksg_summary.json'}")


if __name__ == "__main__":
    main()
