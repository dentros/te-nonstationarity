"""Where does detection fail? Titrating the strength of a real link.

The null control establishes calibration: with the transient excluded the false-positive rate
sits at the nominal level, and without it the rate is 100%. Calibration is not power. Every link
in the positive control carries a similar, and fairly strong, coupling, so the experiment cannot
say whether excluding the transient also destroys links that are real but weak. A procedure that
never fires is perfectly calibrated and useless.

This script varies the coupling strength continuously and finds the point at which each procedure
stops detecting. The construction starts from exactly the streams the null control uses, two
Q-learners trained in separate, non-interacting matches, so the shared exploration-decay trend
that drives the false positives is present at full force. A real link of controlled strength is
then written into the target,

    X_t = Y_{t-1}   with probability c,      X_t = X0_t   otherwise,

with X0 the agent's own uncoupled action. At c = 0 this is the null control exactly, which serves
as an internal check that the titration reproduces the published rates. At c = 1 the target copies
the source outright. Everything between is a real directed link whose strength is known and whose
background is the same non-stationary drift the paper is about.

Four procedures are compared on the identical data:

  ablation      unconditional transfer entropy on the full, untrimmed series, permutation
                surrogate. This is what the platform implements and what reaches 100% on the null.
  recommended   unconditional transfer entropy on the post-transient tail only, permutation
                surrogate. This is the paper's recommendation. It discards two thirds of the data.
  conditioned   block-conditioned transfer entropy on the full series with within-block
                permutation surrogates. This is the alternative the paper proposes, which keeps
                the data.
  within_block  the ordinary unconditional statistic on the full series, tested against
                surrogates permuted within blocks of training time. Nothing is conditioned on and
                nothing is discarded; only the null model changes.

The question the ablation arm answers is not whether it detects, since it flags everything, but
how much of its apparent sensitivity is real. The comparison that matters is recommended against
conditioned at equal false-positive rate, which the c = 0 row supplies.

The fourth arm was added on 2026-09-03 and should have been here from the start. It is the
construction the abstract leads with, and it reaches the size of the test in both games, but
until it appeared in this sweep it had calibration evidence and no sensitivity evidence at all.
Section IV-B argues twice that calibration without sensitivity is worthless, and that argument
applies to our own recommendation as much as to the ablation it was written against.

Writes results/effect_size_titration_summary.json, checkpointing per seed.

Run with the GameBrains venv interpreter, from this directory:
    "<...>/gamebrains/.venv/Scripts/python.exe" run_effect_size_titration.py [n_seeds]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

_GAMEBRAINS_PARENT = Path(__file__).resolve().parents[3] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from run_conditional_te import _blocks, _conditional_te, _streams

N_SEEDS_DEFAULT = 10
ROUNDS = 12000
BURN_IN = 8000            # same cutoff as the rest of the paper
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
N_BLOCKS = 32             # the block count the conditioning experiment settled on
ALPHA = 0.05
COUPLINGS = (0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG_DIR = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
# Per-pair p-values, not just per-seed counts: the three procedures run on identical pairs, so the
# comparison between them is paired and McNemar needs the pairing. An earlier checkpoint under a
# different name holds counts only and is superseded; it is left in place rather than deleted.
# Named as raw data rather than as a checkpoint, although it serves as both. The packaging step
# in build_packages.py excludes anything ending in _checkpoint.jsonl as a working artefact, and
# these per-pair p-values are the record the paired McNemar tests are computed from, so they
# belong in the supplementary material.
CHECKPOINT = OUT / "effect_size_titration_pairs.jsonl"


def couple(x0: np.ndarray, y: np.ndarray, c: float, rng) -> np.ndarray:
    """Write a lag-1 link of strength c from y into x0, leaving the rest of x0 intact.

    The copy mask is drawn once per pair and per coupling, so the same underlying trajectories are
    reused across the sweep and the only thing that varies along the axis is the link.
    """
    x = x0.copy()
    if c <= 0.0:
        return x
    take = rng.random(len(x) - 1) < c
    x[1:][take] = y[:-1][take]
    return x


def _within_block_permutation(z_order: np.ndarray, z: np.ndarray, rng) -> np.ndarray:
    """Indices that permute within each block and leave the block assignment untouched.

    Equivalent to permuting each block's positions separately, as run_conditional_te does with an
    explicit loop, but obtained from a single lexsort. The loop costs a Python iteration per block
    per surrogate, which dominates the runtime once the sweep is over seven couplings and three
    procedures.
    """
    shuffled = np.lexsort((rng.random(len(z)), z))
    out = np.empty(len(z), dtype=np.int64)
    out[z_order] = shuffled
    return out


def p_value(x: np.ndarray, y: np.ndarray, z: np.ndarray, rng) -> float:
    """One-sided surrogate p-value for T(Y -> X | Z), source permuted within blocks of Z.

    With z constant this is the unconditional statistic with a plain permutation surrogate, which
    is what the ablation and recommended arms use.
    """
    observed = _conditional_te(x, y, z)
    z_order = np.lexsort((np.arange(len(z)), z))
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = _conditional_te(x, y[_within_block_permutation(z_order, z, rng)], z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def p_value_split(x: np.ndarray, y: np.ndarray, z_stat: np.ndarray, z_surr: np.ndarray,
                  rng) -> float:
    """As `p_value`, but with the conditioning set and the surrogate blocks set separately.

    `p_value` ties them together, which is right for the three original arms but cannot express
    the construction the paper recommends: the ordinary unconditional statistic tested against
    surrogates permuted within blocks of training time. That arm is the one the abstract leads
    with, and until it appears here it has calibration evidence and no sensitivity evidence,
    which is the standard Section IV-B sets and then fails to apply to it.
    """
    observed = _conditional_te(x, y, z_stat)
    z_order = np.lexsort((np.arange(len(z_surr)), z_surr))
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = _conditional_te(x, y[_within_block_permutation(z_order, z_surr, rng)], z_stat)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def _arms(x_full: np.ndarray, y_full: np.ndarray, seed_key: int) -> dict[str, float]:
    """The four procedures on one coupled pair. Each gets its own generator seeded identically,
    so a difference between arms is never a difference in the surrogate draw."""
    z_flat_full = np.zeros(ROUNDS, dtype=np.int64)
    z_flat_tail = np.zeros(ROUNDS - BURN_IN, dtype=np.int64)
    z_blocks = _blocks(ROUNDS, N_BLOCKS)
    x_tail, y_tail = x_full[BURN_IN:], y_full[BURN_IN:]
    return {
        "ablation": p_value(x_full, y_full, z_flat_full, np.random.default_rng(seed_key)),
        "recommended": p_value(x_tail, y_tail, z_flat_tail, np.random.default_rng(seed_key)),
        "conditioned": p_value(x_full, y_full, z_blocks, np.random.default_rng(seed_key)),
        "within_block": p_value_split(x_full, y_full, z_flat_full, z_blocks,
                                      np.random.default_rng(seed_key)),
    }


def run_seed(seed: int) -> dict:
    """Per-pair p-values for one seed, over every coupling and every arm.

    The p-values are kept rather than only their counts, since the three arms run on the identical
    pairs and the comparison between them is therefore paired. Discarding the pairing would leave
    only an unpaired difference of proportions, which is the weaker test.
    """
    streams = _streams(seed)
    rng = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    rng.shuffle(pairs)
    pairs = pairs[:N_PAIRS]

    p_values = {f"{c:g}": {"ablation": [], "recommended": [], "conditioned": [], "within_block": []}
                for c in COUPLINGS}
    te_tail_bits = {f"{c:g}": [] for c in COUPLINGS}
    for (i, j) in pairs:
        x0, y = streams[i], streams[j]
        for c in COUPLINGS:
            key = f"{c:g}"
            x = couple(x0, y, c, np.random.default_rng(seed * 7919 + i * 131 + j * 17))
            for arm, p in _arms(x, y, seed * 977 + i * 31 + j).items():
                p_values[key][arm].append(p)
            te_tail_bits[key].append(
                _conditional_te(x[BURN_IN:], y[BURN_IN:],
                                np.zeros(ROUNDS - BURN_IN, dtype=np.int64)))
    return {
        "seed": seed,
        "n_pairs": len(pairs),
        "pairs": [list(p) for p in pairs],
        "p_values": p_values,
        "hits": {k: {arm: int(np.sum(np.asarray(v) < ALPHA)) for arm, v in d.items()}
                 for k, d in p_values.items()},
        "te_tail_bits_mean": {k: float(np.mean(v)) for k, v in te_tail_bits.items()},
    }


def mcnemar_exact(a_hits: np.ndarray, b_hits: np.ndarray) -> dict:
    """Exact McNemar test on two paired boolean detection vectors.

    Counts the pairs where exactly one procedure fired and refers the split to a two-sided
    binomial test at 1/2. The concordant pairs carry no information about which procedure is
    better and are excluded, which is the whole point of the paired design.
    """
    b = int(np.sum(a_hits & ~b_hits))       # a detected, b did not
    c = int(np.sum(~a_hits & b_hits))       # b detected, a did not
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0}
    p = float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))
    return {"b": b, "c": c, "n_discordant": n, "p_value": p}


def make_figure(results: dict, n_seeds: int, out_path: Path) -> None:
    """Detection rate against coupling strength, one line per procedure.

    The couplings are placed at equal spacing rather than on a linear axis, since they are
    geometric and a linear axis would compress the entire transition region into the left margin.
    Error bars are the standard error across seeds.
    """
    xs = np.arange(len(COUPLINGS))
    styles = {
        "ablation": ("#b5541f", "s", "no transient exclusion (ablation)"),
        "recommended": ("#3d6b8a", "o", "transient excluded (recommended)"),
        "conditioned": ("#5c8a6b", "^", f"block-conditioned, {N_BLOCKS} blocks"),
    }
    plt.figure(figsize=(5.2, 3.2))
    for arm, (color, marker, label) in styles.items():
        ys = np.array([results[f"{c:g}"][arm]["fraction"] for c in COUPLINGS])
        err = np.array([results[f"{c:g}"][arm]["seed_sd"] for c in COUPLINGS]) / np.sqrt(n_seeds)
        plt.errorbar(xs, ys, yerr=err, color=color, marker=marker, markersize=5,
                     linewidth=1.4, capsize=3, label=label)
    plt.axhline(0.05, color="gray", linestyle="--", linewidth=1)
    plt.text(len(COUPLINGS) - 0.1, 0.075, r"nominal $\alpha$=0.05", fontsize=7, color="gray",
             ha="right")
    plt.xticks(xs, ["0\n(null)"] + [f"{c:g}" for c in COUPLINGS[1:]], fontsize=8)
    plt.xlabel("coupling strength $c$ (probability the target copies the source)", fontsize=8)
    plt.ylabel("fraction of pairs\nsurrogate-significant")
    plt.ylim(-0.04, 1.12)
    plt.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.92))
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _load_checkpoint() -> list[dict]:
    if not CHECKPOINT.exists():
        return []
    with open(CHECKPOINT, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else N_SEEDS_DEFAULT
    seeds = list(range(n_seeds))

    per_seed = _load_checkpoint()
    done = {r["seed"] for r in per_seed}
    if done:
        print(f"Resuming: {len(done)} seed(s) already in {CHECKPOINT.name}")

    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        rec = run_seed(seed)
        per_seed.append(rec)
        with open(CHECKPOINT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        line = "  ".join(f"c={k}:{rec['hits'][k]['recommended'] / rec['n_pairs']:.2f}"
                         f"/{rec['hits'][k]['conditioned'] / rec['n_pairs']:.2f}"
                         for k in rec["hits"])
        print(f"[seed {seed}] {time.time() - t0:.0f}s  rec/cond  {line}", flush=True)

    per_seed = [r for r in per_seed if r["seed"] in set(seeds)]
    per_seed.sort(key=lambda r: r["seed"])
    total_pairs = sum(r["n_pairs"] for r in per_seed)

    results = {}
    for c in COUPLINGS:
        key = f"{c:g}"
        entry = {"coupling": c,
                 "mean_te_post_transient_bits": float(
                     np.mean([r["te_tail_bits_mean"][key] for r in per_seed]))}
        detected = {}
        for arm in ("ablation", "recommended", "conditioned", "within_block"):
            detected[arm] = np.concatenate(
                [np.asarray(r["p_values"][key][arm]) < ALPHA for r in per_seed])
            rates = np.array([r["hits"][key][arm] / r["n_pairs"] for r in per_seed])
            entry[arm] = {"n_significant": int(detected[arm].sum()), "n_pairs": total_pairs,
                          "fraction": float(detected[arm].mean()),
                          "seed_sd": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0}
        # Paired comparison of the two procedures that actually control the false-positive rate.
        # b counts pairs the recommended procedure caught and conditioning missed, c the reverse.
        entry["mcnemar_recommended_vs_conditioned"] = mcnemar_exact(
            detected["recommended"], detected["conditioned"])
        results[key] = entry

    summary = {
        "description": "Detection rate against coupling strength for the ablation, the "
                       "recommended transient exclusion, and block-conditioned transfer entropy. "
                       "Coupling 0 is the null control, where any detection is a false positive.",
        "seeds": seeds, "rounds": ROUNDS, "burn_in": BURN_IN, "alpha": ALPHA,
        "n_blocks_conditioned": N_BLOCKS, "surrogates_per_pair": N_SURROGATES,
        "couplings": list(COUPLINGS), "results": results,
    }
    with open(OUT / "effect_size_titration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    make_figure(results, len(per_seed), FIG_DIR / "effect_size_titration.png")

    print(f"\n=== Detection rate vs coupling strength, {len(per_seed)} seeds, "
          f"{total_pairs} pairs per cell ===")
    print(f"{'c':>6} {'TE_tail(bits)':>14} {'ablation':>10} {'recommended':>12} "
          f"{'conditioned':>12} {'McNemar p':>11}")
    for c in COUPLINGS:
        r = results[f"{c:g}"]
        m = r["mcnemar_recommended_vs_conditioned"]
        print(f"{c:>6.2f} {r['mean_te_post_transient_bits']:>14.5f} "
              f"{r['ablation']['fraction']:>10.3f} {r['recommended']['fraction']:>12.3f} "
              f"{r['conditioned']['fraction']:>12.3f} {m['p_value']:>11.2e}"
              f"   ({m['b']} vs {m['c']} discordant)")
    print(f"\nWrote {OUT / 'effect_size_titration_summary.json'}")


if __name__ == "__main__":
    main()
