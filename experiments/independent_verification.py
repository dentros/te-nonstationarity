"""
Independent numerical cross-check of the MI/TE numbers reported in the Case Study section.

This script shares no code with gamebrains.metrics.information (the module case_study.py calls to
produce the headline numbers). It re-derives the same estimator -- discrete plug-in entropy with
Miller-Madow correction, combined into MI via H(X)+H(Y)-H(X,Y) and into TE via the four-term
conditional-entropy identity -- through an independently written implementation: counting is done
via np.unique/return_counts and explicit N-dimensional contingency tables throughout, rather than
np.bincount and the flat joint-symbol encoding gamebrains.metrics.information uses. Because both
implementations target the same estimator on the same finite sample, a bug-free pair should agree
to floating-point precision; this is a check on implementation correctness, not a comparison of
two different estimators.

Only the raw action/observation arrays are reused from case_study.py (via run_qlearning_experiment
and tail_records, which are pure data-generation/slicing, not the estimators under test); the same
GameBrains agents and PGG environment used throughout the paper (deterministic given seed=0).

Run with the GameBrains venv interpreter (same environment as case_study.py):
    "<gametheoretic platform>/gamebrains/.venv/Scripts/python.exe" independent_verification.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from case_study import (BURN_IN_DEFAULT, QL_ROUNDS_DEFAULT, SEED,
                        run_qlearning_experiment, tail_records)

QL_ROUNDS = QL_ROUNDS_DEFAULT
BURN_IN = BURN_IN_DEFAULT
HERE = Path(__file__).resolve().parent


def _entropy_bits_mm_independent(symbols: np.ndarray) -> float:
    """Miller-Madow-corrected discrete plug-in entropy, in bits -- written independently of
    gamebrains.metrics.information._entropy_bits_mm and case_study.py's own _entropy_bits_mm:
    counts via np.unique(..., return_counts=True) rather than np.bincount."""
    n = symbols.size
    _, counts = np.unique(symbols, return_counts=True)
    p = counts / n
    h_plugin = float(-np.sum(p * np.log2(p)))
    k = counts.size
    correction = (k - 1) / (2.0 * n * np.log(2))
    return h_plugin + correction


def _mi_bits_independent(x: np.ndarray, y: np.ndarray) -> float:
    """I(X;Y) in bits via H(X) + H(Y) - H(X,Y), each term Miller-Madow-corrected, using a joint
    symbol built from np.unique on stacked pairs rather than gamebrains' mixed-radix encoding
    (x * y_cardinality + y)."""
    joint = np.unique(np.stack([x, y], axis=1), axis=0, return_inverse=True)[1]
    return (_entropy_bits_mm_independent(x) + _entropy_bits_mm_independent(y)
            - _entropy_bits_mm_independent(joint))


def _te_bits_independent(x_prev: np.ndarray, y_prev: np.ndarray, y_t: np.ndarray) -> float:
    """T(X->Y) at lag 1 in bits via the four-term conditional-entropy identity
    H(Y_t,Y_prev) + H(X_prev,Y_prev) - H(Y_prev) - H(Y_t,X_prev,Y_prev), each term Miller-Madow
    corrected, using np.unique-based joint symbols throughout rather than gamebrains' explicit
    binary-radix encoding (y_t*4 + x_prev*2 + y_prev, etc.)."""
    yt_yprev = np.unique(np.stack([y_t, y_prev], axis=1), axis=0, return_inverse=True)[1]
    xprev_yprev = np.unique(np.stack([x_prev, y_prev], axis=1), axis=0, return_inverse=True)[1]
    yt_xprev_yprev = np.unique(np.stack([y_t, x_prev, y_prev], axis=1), axis=0, return_inverse=True)[1]
    return (_entropy_bits_mm_independent(yt_yprev) + _entropy_bits_mm_independent(xprev_yprev)
            - _entropy_bits_mm_independent(y_prev) - _entropy_bits_mm_independent(yt_xprev_yprev))


def main() -> None:
    print("Regenerating the same Q-learning roster data (seed=0, deterministic)...")
    ql_records, ql_roster = run_qlearning_experiment(rounds=QL_ROUNDS, seed=SEED)
    ql_tail = tail_records(ql_records, burn_in=BURN_IN)

    actions = ql_tail["actions"]
    cooperators = ql_tail["cooperators"]

    # Reconstruct the same shared lag-1 public observation used by mutual_information_per_agent.
    obs = np.empty(cooperators.shape[0], dtype=np.int64)
    obs[0] = 6  # PublicGoodsGame(n_agents=5).start_state == n_agents + 1
    obs[1:] = cooperators[:-1]

    with open(HERE / "results" / "all_experiments_summary.json", encoding="utf-8") as f:
        reported = json.load(f)["per_seed"][0]

    tol = 1e-9
    print("\n=== Mutual information: independent re-derivation (same estimator, separate code) ===")
    names = [a.name for a in ql_roster]
    mi_ok = True
    for i, name in enumerate(names):
        independent = _mi_bits_independent(obs, actions[:, i])
        gamebrains_value = reported["mi_qlearning_roster"][name]
        diff = abs(independent - gamebrains_value)
        status = "MATCH" if diff < tol else "MISMATCH"
        mi_ok = mi_ok and (diff < tol)
        print(f"  {name:6s}  gamebrains={gamebrains_value:.10f}  independent={independent:.10f}  "
              f"diff={diff:.2e}  [{status}]")

    print("\n=== Transfer entropy: independent re-derivation (5 spot-check pairs) ===")
    te_ok = True
    spot_check_pairs = [(0, 1), (0, 4), (1, 4), (2, 3), (4, 0)]
    for (i, j) in spot_check_pairs:
        x_prev = actions[:-1, i]
        y_prev = actions[:-1, j]
        y_t = actions[1:, j]
        independent = _te_bits_independent(x_prev, y_prev, y_t)
        gamebrains_value = reported["te_burnin_real_by_pair"][f"{i}->{j}"]["bits"]
        diff = abs(independent - gamebrains_value)
        status = "MATCH" if diff < tol else "MISMATCH"
        te_ok = te_ok and (diff < tol)
        print(f"  {i}->{j}  gamebrains={gamebrains_value:.10f}  independent={independent:.10f}  "
              f"diff={diff:.2e}  [{status}]")

    print(f"\nOverall: MI {'MATCHES' if mi_ok else 'DOES NOT MATCH'} independently; "
          f"TE (spot-checked pairs) {'MATCHES' if te_ok else 'DOES NOT MATCH'} independently.")

    print("\n=== Transfer entropy: third-party cross-check via pyinform (Moore et al. 2018) ===")
    try:
        from pyinform.transferentropy import transfer_entropy as pyinform_te
    except ImportError:
        print("  pyinform not installed -- skipping third-party cross-check "
              "(pip install pyinform).")
        return

    pyinform_tol = 5e-4  # pyinform does not apply Miller-Madow correction; small gaps expected
    pyinform_ok = True
    for (i, j) in spot_check_pairs:
        x = actions[:, i].astype(np.int32)
        y = actions[:, j].astype(np.int32)
        pyinform_value = float(pyinform_te(x, y, k=1))
        gamebrains_value = reported["te_burnin_real_by_pair"][f"{i}->{j}"]["bits"]
        diff = abs(pyinform_value - gamebrains_value)
        status = "MATCH" if diff < pyinform_tol else "MISMATCH"
        pyinform_ok = pyinform_ok and (diff < pyinform_tol)
        print(f"  {i}->{j}  gamebrains={gamebrains_value:.10f}  pyinform={pyinform_value:.10f}  "
              f"diff={diff:.2e}  [{status}]")
    print(f"\nThird-party (pyinform) cross-check: "
          f"{'CONSISTENT' if pyinform_ok else 'INCONSISTENT'} (tolerance {pyinform_tol:.0e} bits, "
          f"see module docstring re: bias-correction difference).")


if __name__ == "__main__":
    main()
