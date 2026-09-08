"""Is it the trend, or is it the low entropy that comes with the trend?

Section IV-K reports a confound it cannot resolve from the RL runs. Seeds whose series are less
stationary also have lower marginal entropy; the two predictors correlate at r = -0.45, and
partialling entropy out leaves the stationarity association at r = -0.32, p = 0.045. It survives,
but weakened, and with a second factor of equal standing beside it. Observational data from the
agents cannot separate them, because in those runs the anneal produces both at once.

Synthetic series can, because the two can be set independently. Nothing here involves agents,
learning, or a game; these are Bernoulli sequences with a prescribed mean profile, which is the
point: if the failure reproduces on them, it belongs to the statistic and the null model rather
than to anything about reinforcement learning.

One property of binary series constrains what any such experiment can show, and we state it
rather than work around it. For a binary variable the marginal entropy is a deterministic
function of the mean, H = H(p), so a series whose mean drifts necessarily has drifting entropy;
the two cannot be decoupled within one series. What can be separated is the *level* of entropy
from the *presence of a trend*, and that is what the arms below do.

  A  drift            p(t) falls 0.50 -> 0.021 on the exploration schedule's own decay
  B  const-marginal   p(t) = pbar, the drifting arm's pooled mean, so arm A and arm B have the
                      *identical pooled marginal distribution* and therefore identical pooled
                      marginal entropy, 0.468 bits. They differ in the trend and in nothing else.
  C  const-low-H      p(t) = q with H(q) equal to arm A's time-averaged entropy, 0.385 bits.
                      Lower entropy than arm A's pooled figure, and still no trend.
  D  anti-drift       half the streams fall and half rise, pairs drawn across the two groups.
                      Both members drift; only the direction of the relationship differs.

A against B is the decisive contrast: same marginal, same entropy, trend or no trend. C tests the
alternative reading directly, that a low entropy level is what does the damage. D asks whether
the mechanism needs the trends to agree in sign.

Writes results/synthetic_drift_summary.json, checkpointing each seed as it lands.

    py run_synthetic_drift.py             at most 25 more seeds, then stop
    py run_synthetic_drift.py --all       run to completion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as st
from scipy.optimize import brentq
from statsmodels.stats.proportion import proportion_confint

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from provenance import stamp
from run_conditional_te import _conditional_te

SEEDS = list(range(100))
ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
REALIZED_SIZE = 10 / 201
DECAY = 0.9995           # the exploration schedule's own decay
P_FLOOR, P_START = 0.02, 0.50
OUT = _HERE / "results" / "synthetic_drift_summary.json"
CKPT = _HERE / "results" / "synthetic_drift_checkpoint.jsonl"

ARMS = ("drift", "const_marginal", "const_low_entropy", "anti_drift")


def _h(q: float) -> float:
    return float(-(q * np.log2(q) + (1 - q) * np.log2(1 - q)))


def _profiles() -> dict[str, np.ndarray]:
    """The mean profile of each arm, all on the same 12,000 rounds."""
    t = np.arange(ROUNDS)
    falling = P_FLOOR + (P_START - P_FLOOR) * DECAY ** t
    pbar = float(falling.mean())
    mean_h = float(np.mean([_h(v) for v in falling]))
    q = brentq(lambda v: _h(v) - mean_h, 1e-9, 0.5)
    return {
        "falling": falling,
        "rising": falling[::-1].copy(),
        "const_marginal": np.full(ROUNDS, pbar),
        "const_low_entropy": np.full(ROUNDS, q),
        "_meta": np.array([pbar, _h(pbar), mean_h, q]),
    }


def _streams(profile: np.ndarray, rng: np.random.Generator, n: int) -> list[np.ndarray]:
    return [(rng.random(ROUNDS) < profile).astype(np.int8) for _ in range(n)]


def _p_value(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """The paper's own test: unconditional TE against whole-series permutation surrogates."""
    z = np.zeros(len(x), dtype=np.int64)
    observed = _conditional_te(x, y, z)
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = _conditional_te(x, rng.permutation(y), z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def one_seed(seed: int, prof: dict[str, np.ndarray]) -> dict[str, list[int]]:
    """Returns {arm: [n_significant, n_pairs]} for this seed."""
    out = {}
    pick = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    pick.shuffle(pairs)
    pairs = pairs[:N_PAIRS]

    for arm in ARMS:
        gen = np.random.default_rng(seed * 7919 + ARMS.index(arm))
        if arm == "anti_drift":
            # Half fall, half rise; only cross-group pairs, so both members drift and the
            # trends disagree in sign. 3 x 3 x 2 = 18 ordered pairs.
            streams = (_streams(prof["falling"], gen, N_STREAMS // 2)
                       + _streams(prof["rising"], gen, N_STREAMS // 2))
            use = [(i, j) for i in range(3) for j in range(3, 6)]
            use += [(j, i) for (i, j) in use]
        else:
            key = "falling" if arm == "drift" else arm
            streams = _streams(prof[key], gen, N_STREAMS)
            use = pairs

        hits = 0
        for (i, j) in use:
            if _p_value(streams[i], streams[j],
                        np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA:
                hits += 1
        out[arm] = [hits, len(use)]
    return out


def _load_ckpt() -> dict[int, dict]:
    got = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                got[r["seed"]] = r["arms"]
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=25)
    args = ap.parse_args()

    prof = _profiles()
    pbar, h_pooled, h_mean, q = prof["_meta"]
    have = _load_ckpt()
    todo = [s for s in SEEDS if s not in have]
    print(f"  pooled mean {pbar:.4f}, pooled entropy {h_pooled:.4f} bits, "
          f"time-averaged entropy {h_mean:.4f} bits, matched constant {q:.4f}")
    print(f"  {len(have)}/100 seeds done, {len(todo)} to go")

    CKPT.parent.mkdir(exist_ok=True)
    for n, seed in enumerate(todo if args.all else todo[:args.batch], 1):
        arms = one_seed(seed, prof)
        have[seed] = arms
        with CKPT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"seed": seed, "arms": arms}) + "\n")
        print(f"  [seed {seed:3d}] " + "  ".join(f"{a.split('_')[0]}:{arms[a][0]:2d}"
                                                for a in ARMS) + f"   ({n})", flush=True)

    missing = [s for s in SEEDS if s not in have]
    if missing:
        print(f"\n  {len(missing)} seeds still missing; run again to continue.")
        return

    results = {}
    for arm in ARMS:
        k = sum(have[s][arm][0] for s in SEEDS)
        n = sum(have[s][arm][1] for s in SEEDS)
        lo, hi = proportion_confint(k, n, method="wilson")
        p = st.binomtest(k, n, REALIZED_SIZE).pvalue
        results[arm] = {
            "n_significant": k, "n_pairs": n, "fraction": k / n,
            "wilson_95": [lo, hi], "binom_p_vs_realized_size": p,
            "verdict": ("at nominal" if p >= 0.05
                        else "below nominal" if k / n < REALIZED_SIZE else "above nominal"),
        }

    a, b = results["drift"], results["const_marginal"]
    fisher = st.fisher_exact([[a["n_significant"], a["n_pairs"] - a["n_significant"]],
                              [b["n_significant"], b["n_pairs"] - b["n_significant"]]])

    payload = {
        "description": "Synthetic Bernoulli series separating the level of marginal entropy from "
                       "the presence of a trend. No agents, no learning, no game. Arms A and B "
                       "share a pooled marginal distribution exactly and differ only in whether "
                       "the mean drifts.",
        "provenance": stamp(), "seeds": SEEDS, "rounds": ROUNDS,
        "pairs_per_seed": N_PAIRS, "surrogates_per_pair": N_SURROGATES, "alpha": ALPHA,
        "realized_test_size": REALIZED_SIZE,
        "schedule": {"decay": DECAY, "p_start": P_START, "p_floor": P_FLOOR,
                     "pooled_mean": pbar, "pooled_entropy_bits": h_pooled,
                     "time_averaged_entropy_bits": h_mean, "matched_constant": q},
        "results": results,
        "drift_vs_const_marginal_fisher_p": float(fisher[1]),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Synthetic series, null control by construction ===")
    print(f"  {'arm':22s} {'flagged':>14s} {'rate':>8s} {'95% CI':>16s} {'p':>10s}  verdict")
    for arm in ARMS:
        r = results[arm]
        ci = f"[{100 * r['wilson_95'][0]:.2f}, {100 * r['wilson_95'][1]:.2f}]%"
        print(f"  {arm:22s} {r['n_significant']:6d}/{r['n_pairs']:<6d} "
              f"{100 * r['fraction']:7.2f}% {ci:>16s} "
              f"{r['binom_p_vs_realized_size']:10.3g}  {r['verdict']}")
    print(f"\n  drift vs const-marginal, identical pooled entropy: Fisher p = {fisher[1]:.3g}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
