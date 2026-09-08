"""How much does misplacing the burn-in cutoff cost?

The recommended cutoff is derived from the schedule: epsilon reaches its floor of 0.02 at round
ceil(ln(0.02)/ln(0.9995)) = 7,822, so analysis starts at round 8,000. An earlier version of this
experiment cut at 7,000 instead, leaving roughly 800 rounds of residual exploration decay inside
the analysed window.

Section IV-C reported that the null-control rate "rose" under the earlier cutoff without saying by
how much, which makes the claim an anecdote rather than a measurement. This script supplies the
number. Both cutoffs are evaluated on the identical trajectories and the identical control pairs,
so the comparison is paired and is tested with an exact McNemar test, matching the treatment given
to every other paired comparison in the paper.

Writes results/cutoff_sensitivity_summary.json.

Run with the GameBrains venv interpreter, from this directory:
    "<...>/gamebrains/.venv/Scripts/python.exe" run_cutoff_sensitivity.py [n_seeds]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from case_study import (
    QL_ROUNDS_DEFAULT,
    run_qlearning_experiment,
    tail_records,
    te_validation,
)

N_SEEDS_DEFAULT = 20
DERIVED_CUTOFF = 8000      # the schedule-derived value used throughout the paper
EARLY_CUTOFF = 7000        # leaves ~800 rounds of residual decay inside the window
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar on paired boolean detection vectors, as used elsewhere in the paper."""
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        return {"only_derived": n10, "only_early": n01, "n_discordant": 0, "p_value": 1.0}
    p = float(min(1.0, 2.0 * stats.binom.cdf(min(n01, n10), n, 0.5)))
    return {"only_derived": n10, "only_early": n01, "n_discordant": n, "p_value": p}


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else N_SEEDS_DEFAULT
    per_seed = []
    flags = {DERIVED_CUTOFF: [], EARLY_CUTOFF: []}

    for seed in range(n_seeds):
        t0 = time.time()
        records, _ = run_qlearning_experiment(rounds=QL_ROUNDS_DEFAULT, seed=seed)
        row = {"seed": seed}
        for cutoff in (DERIVED_CUTOFF, EARLY_CUTOFF):
            # Identical trajectories, identical control-pair construction, identical surrogate
            # seed: the cutoff is the only thing that differs between the two arms.
            res = te_validation(tail_records(records, burn_in=cutoff),
                                rounds=QL_ROUNDS_DEFAULT, burn_in=cutoff, seed=seed)
            ctrl = res["control"]
            row[str(cutoff)] = {"n_significant": ctrl["n_significant"], "n_pairs": ctrl["n_pairs"]}
            flags[cutoff].extend([True] * ctrl["n_significant"]
                                 + [False] * (ctrl["n_pairs"] - ctrl["n_significant"]))
        per_seed.append(row)
        print(f"[seed {seed}] {time.time() - t0:.0f}s  "
              f"derived {row[str(DERIVED_CUTOFF)]['n_significant']}"
              f"/{row[str(DERIVED_CUTOFF)]['n_pairs']}  "
              f"early {row[str(EARLY_CUTOFF)]['n_significant']}"
              f"/{row[str(EARLY_CUTOFF)]['n_pairs']}", flush=True)

    summary = {"description": "Null-control false-positive rate under the schedule-derived burn-in "
                              "cutoff (8,000) against a cutoff placed 800 rounds too early "
                              "(7,000), Public Goods, paired on identical trajectories.",
               "seeds": list(range(n_seeds)), "rounds": QL_ROUNDS_DEFAULT,
               "derived_cutoff": DERIVED_CUTOFF, "early_cutoff": EARLY_CUTOFF,
               "per_seed": per_seed}

    for cutoff in (DERIVED_CUTOFF, EARLY_CUTOFF):
        n_sig = sum(r[str(cutoff)]["n_significant"] for r in per_seed)
        n_tot = sum(r[str(cutoff)]["n_pairs"] for r in per_seed)
        rates = np.array([r[str(cutoff)]["n_significant"] / r[str(cutoff)]["n_pairs"]
                          for r in per_seed])
        summary[str(cutoff)] = {"n_significant": n_sig, "n_pairs": n_tot,
                                "fraction": n_sig / n_tot,
                                "seed_mean": float(rates.mean()),
                                "seed_sd": float(rates.std(ddof=1))}

    a = np.asarray(flags[DERIVED_CUTOFF])
    b = np.asarray(flags[EARLY_CUTOFF])
    summary["mcnemar_derived_vs_early"] = mcnemar_exact(a, b)

    with open(OUT / "cutoff_sensitivity_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    d, e = summary[str(DERIVED_CUTOFF)], summary[str(EARLY_CUTOFF)]
    m = summary["mcnemar_derived_vs_early"]
    print(f"\n=== Cutoff sensitivity, {n_seeds} seeds ===")
    print(f"  derived cutoff {DERIVED_CUTOFF}: {d['n_significant']}/{d['n_pairs']} = "
          f"{d['fraction']:.4f}")
    print(f"  early cutoff   {EARLY_CUTOFF}: {e['n_significant']}/{e['n_pairs']} = "
          f"{e['fraction']:.4f}")
    print(f"  McNemar p = {m['p_value']:.3e}  "
          f"({m['only_early']} flagged only under the early cutoff, "
          f"{m['only_derived']} only under the derived one)")
    print(f"\nWrote {OUT / 'cutoff_sensitivity_summary.json'}")


if __name__ == "__main__":
    main()
