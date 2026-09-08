"""The KPSS-derived partition at full power, and its sensitivity.

The derived partition removes the one free parameter of the recommended
construction: instead of fixing a block count, it splits recursively until KPSS
accepts each segment. It was reported on 200 pairs of the null control and never
titrated, so two things were unknown: whether its calibration holds at the power
the rest of the paper runs at, and what it costs in sensitivity relative to the
fixed count it would replace.

Both arms are paired. The derived and fixed partitions are evaluated on the same
trajectories, the same pairs and, in the titration, the same injected links, so
the comparison is within-pair and the appropriate test is exact McNemar rather
than Fisher. This is the design error the previous round of this project had to
repair elsewhere, so it is built in here rather than checked afterwards.

Arm 1  null control, 100 seeds x 20 pairs. Nothing connects the runs, so every
       rejection is an error and the target is the realized test size, 10/201.
Arm 2  titration, links of known strength written into the same drifting streams,
       so a detection rate can be read against the rate at which absent links are
       flagged.

Usage: run_adaptive_titration.py [n_seeds_null] [n_seeds_titration]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
_GAMEBRAINS_PARENT = HERE.parents[2] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from run_adaptive_blocks import adaptive_blocks                      # noqa: E402
from run_conditional_te import _blocks, _conditional_te, _streams    # noqa: E402
from run_effect_size_titration import _within_block_permutation, couple  # noqa: E402

ROUNDS = 12000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
ALPHA = 0.05
N_BLOCKS_FIXED = 32       # the count the block sweep settled on, and what the derived rule replaces
COUPLINGS = (0.0, 0.02, 0.04, 0.08)
# Ten outcomes of 201, not eleven: a surrogate p-value is (1 + r) / 201 and rejecting at p < 0.05
# rejects for r <= 9. Every other script here uses this figure and so does the manuscript.
REALIZED_SIZE = 10 / 201

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def p_value(x: np.ndarray, y: np.ndarray, z: np.ndarray, rng) -> float:
    """One-sided surrogate p-value for T(Y -> X | Z), source permuted within blocks of Z."""
    observed = _conditional_te(x, y, z)
    z_order = np.lexsort((np.arange(len(z)), z))
    null = np.empty(N_SURROGATES)
    for s in range(N_SURROGATES):
        null[s] = _conditional_te(x, y[_within_block_permutation(z_order, z, rng)], z)
    return float((1 + np.sum(null >= observed)) / (1 + N_SURROGATES))


def _pairs_for(seed: int) -> list[tuple[int, int]]:
    """The same pair selection the rest of the null-control experiments use."""
    rng = np.random.default_rng(seed + 4242)
    pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
    rng.shuffle(pairs)
    return pairs[:N_PAIRS]


def _mcnemar(b: int, c: int) -> float:
    """Exact McNemar on the discordant counts."""
    if b + c == 0:
        return 1.0
    return float(binomtest(b, b + c, 0.5).pvalue)


def run_null(n_seeds: int) -> dict:
    """Arm 1: derived against fixed partition on the null control, same pairs."""
    z_fixed = _blocks(ROUNDS, N_BLOCKS_FIXED)
    per_seed = {"derived": [], "fixed": []}
    blocks_seen: list[int] = []
    disc = {"derived_only": 0, "fixed_only": 0}
    tot = 0
    t0 = time.time()

    for seed in range(n_seeds):
        full = _streams(seed)
        hits = {"derived": 0, "fixed": 0}
        for (i, j) in _pairs_for(seed):
            x, y = full[i], full[j]
            z_der = adaptive_blocks(x, y)
            blocks_seen.append(int(z_der.max()) + 1)

            # Identical generator seeds, so the two arms differ only in the partition.
            d = p_value(x, y, z_der, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA
            f = p_value(x, y, z_fixed, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA
            hits["derived"] += int(d)
            hits["fixed"] += int(f)
            disc["derived_only"] += int(d and not f)
            disc["fixed_only"] += int(f and not d)
            tot += 1
        for k in per_seed:
            per_seed[k].append(hits[k] / N_PAIRS)
        el = time.time() - t0
        print(f"  [null seed {seed}] derived {np.mean(per_seed['derived']):.4f}  "
              f"fixed {np.mean(per_seed['fixed']):.4f}  "
              f"blocks median {int(np.median(blocks_seen))}  "
              f"{el / (seed + 1):.1f}s/seed", flush=True)

    out = {"n_seeds": n_seeds, "n_pairs": tot, "blocks_derived": {
        "median": float(np.median(blocks_seen)), "min": int(np.min(blocks_seen)),
        "max": int(np.max(blocks_seen)), "mean": float(np.mean(blocks_seen))}}
    for k in ("derived", "fixed"):
        n_sig = int(round(sum(per_seed[k]) * N_PAIRS))
        out[k] = {
            "n_significant": n_sig, "n_pairs": tot, "fraction": n_sig / tot,
            "per_seed": per_seed[k], "seed_sd": float(np.std(per_seed[k])),
            "binom_p_vs_realized_size": float(
                binomtest(n_sig, tot, REALIZED_SIZE).pvalue)}
    out["paired"] = {
        "derived_only": disc["derived_only"], "fixed_only": disc["fixed_only"],
        "mcnemar_p": _mcnemar(disc["derived_only"], disc["fixed_only"]),
        "wilcoxon_p": float(wilcoxon(per_seed["derived"], per_seed["fixed"],
                                     zero_method="zsplit").pvalue)}
    return out


def run_titration(n_seeds: int) -> dict:
    """Arm 2: detection against coupling strength, derived against fixed, same links."""
    z_fixed = _blocks(ROUNDS, N_BLOCKS_FIXED)
    results: dict[str, dict] = {}
    t0 = time.time()
    per_seed = {f"{c:g}": {"derived": [], "fixed": []} for c in COUPLINGS}
    disc = {f"{c:g}": {"derived_only": 0, "fixed_only": 0} for c in COUPLINGS}

    for seed in range(n_seeds):
        full = _streams(seed)
        hits = {f"{c:g}": {"derived": 0, "fixed": 0} for c in COUPLINGS}
        for (i, j) in _pairs_for(seed):
            x0, y = full[i], full[j]
            for c in COUPLINGS:
                key = f"{c:g}"
                # The copy mask is drawn from a generator that depends only on the pair
                # and the coupling, so both arms see the identical injected link.
                x = couple(x0, y, c, np.random.default_rng(seed * 7919 + i * 131 + j * 17))
                z_der = adaptive_blocks(x, y)
                d = p_value(x, y, z_der, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA
                f = p_value(x, y, z_fixed, np.random.default_rng(seed * 977 + i * 31 + j)) < ALPHA
                hits[key]["derived"] += int(d)
                hits[key]["fixed"] += int(f)
                disc[key]["derived_only"] += int(d and not f)
                disc[key]["fixed_only"] += int(f and not d)
        for key in hits:
            for arm in ("derived", "fixed"):
                per_seed[key][arm].append(hits[key][arm] / N_PAIRS)
        el = time.time() - t0
        line = "  ".join(
            f"c={k}: {np.mean(per_seed[k]['derived']):.3f}/{np.mean(per_seed[k]['fixed']):.3f}"
            for k in per_seed)
        print(f"  [titr seed {seed}] {line}  {el / (seed + 1):.1f}s/seed", flush=True)

    n_tot = n_seeds * N_PAIRS
    for c in COUPLINGS:
        key = f"{c:g}"
        entry = {"coupling": c, "n_pairs": n_tot}
        for arm in ("derived", "fixed"):
            n_sig = int(round(sum(per_seed[key][arm]) * N_PAIRS))
            entry[arm] = {"n_significant": n_sig, "fraction": n_sig / n_tot,
                          "per_seed": per_seed[key][arm],
                          "seed_sd": float(np.std(per_seed[key][arm]))}
        entry["paired"] = {
            "derived_only": disc[key]["derived_only"],
            "fixed_only": disc[key]["fixed_only"],
            "mcnemar_p": _mcnemar(disc[key]["derived_only"], disc[key]["fixed_only"])}
        results[key] = entry
    return {"n_seeds": n_seeds, "couplings": list(COUPLINGS), "results": results}


def main() -> None:
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n_titr = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    print(f"=== Arm 1: null control, derived vs fixed partition, {n_null} seeds ===")
    null = run_null(n_null)
    print(f"\n=== Arm 2: titration, derived vs fixed partition, {n_titr} seeds ===")
    titr = run_titration(n_titr)

    summary = {
        "description": "The KPSS-derived partition against the fixed block count it would "
                       "replace, on the null control at full power and under injected links "
                       "of known strength. Both arms are paired: identical trajectories, "
                       "pairs and links, so the arms differ only in the partition.",
        "rounds": ROUNDS, "n_pairs_per_seed": N_PAIRS,
        "n_blocks_fixed": N_BLOCKS_FIXED, "surrogates_per_pair": N_SURROGATES,
        "alpha": ALPHA, "realized_size": REALIZED_SIZE,
        "null_control": null, "titration": titr}
    path = OUT / "adaptive_titration_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== Null control, {null['n_pairs']} pairs ===")
    for k in ("derived", "fixed"):
        e = null[k]
        print(f"  {k:8s}: {e['n_significant']:4d}/{e['n_pairs']} = {e['fraction']:.4f}  "
              f"(vs realized size {REALIZED_SIZE:.4f}, p = {e['binom_p_vs_realized_size']:.3g})")
    p = null["paired"]
    print(f"  paired: derived only {p['derived_only']}, fixed only {p['fixed_only']}, "
          f"McNemar p = {p['mcnemar_p']:.3g}; Wilcoxon over seeds p = {p['wilcoxon_p']:.3g}")
    b = null["blocks_derived"]
    print(f"  blocks chosen: median {b['median']:.0f} (range {b['min']} to {b['max']})")

    print(f"\n=== Titration, {titr['n_seeds']} seeds ===")
    for c in COUPLINGS:
        e = titr["results"][f"{c:g}"]
        print(f"  c = {c:<5g}: derived {e['derived']['fraction']:.4f}  "
              f"fixed {e['fixed']['fraction']:.4f}  "
              f"(derived only {e['paired']['derived_only']}, "
              f"fixed only {e['paired']['fixed_only']}, "
              f"McNemar p = {e['paired']['mcnemar_p']:.3g})")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
