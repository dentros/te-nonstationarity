"""Verification of the conditional transfer-entropy routine behind the recommendation.

The headline result of this paper, the within-block surrogate, is computed by
`_conditional_te` in run_conditional_te.py rather than by the platform's
`transfer_entropy_pairwise`. That routine was not covered by
independent_verification.py, which checks entropy, mutual information and the
bivariate transfer entropy only. This script closes that gap in three steps.

1. Reduction. With a constant conditioning variable, T(Y->X|Z) must equal the
   bivariate T(Y->X). The unconditional arms pass z = zeros, so this is the
   exact call the recommendation makes. Checked against the platform's _te_bits
   and against the independently written _te_bits_independent, both of which are
   already cross-checked against pyinform.

2. Conditioning on a genuine variable. With a non-constant Z, no bivariate
   routine gives the reference value, so the identity is checked instead against
   a direct computation from the four joint tables built with a different
   encoding (np.unique on stacked columns rather than radix bincount).

3. Known-answer cases. Z d-separating X and Y must drive the conditional value
   to the estimator's small-sample floor, and a deterministic copy Y -> X must
   return close to the entropy of the source.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_PLATFORM = Path(__file__).resolve().parents[3] / "gametheoretic platform" / "gamebrains"
sys.path.insert(0, str(_PLATFORM.parent))

from gamebrains.metrics.information import _te_bits  # noqa: E402

from independent_verification import _te_bits_independent  # noqa: E402
from run_conditional_te import _conditional_te, _entropy_mm  # noqa: E402

TOL = 1e-12


def _direct_conditional_te(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """T(Y->X|Z) from the same identity but with a different joint encoding.

    Uses np.unique over stacked columns to index the joint tables, so no radix
    arithmetic is shared with the implementation under test.
    """
    x_next, x_prev, y_prev, z_prev = x[1:], x[:-1], y[:-1], z[:-1]

    def h(*cols) -> float:
        stacked = np.stack(cols, axis=1)
        _, counts = np.unique(stacked, axis=0, return_counts=True)
        return _entropy_mm(counts)

    return (h(x_next, x_prev, z_prev) - h(x_prev, z_prev)) - (
        h(x_next, x_prev, y_prev, z_prev) - h(x_prev, y_prev, z_prev)
    )


def main() -> None:
    rng = np.random.default_rng(20260907)
    n = 4000
    failures = 0

    print("=== 1. Reduction to the bivariate routine at constant Z ===")
    print("    (this is the exact call the within-block recommendation makes)")
    for trial in range(5):
        x = rng.integers(0, 2, n)
        y = rng.integers(0, 2, n)
        z = np.zeros(n, dtype=np.int64)

        got = _conditional_te(x, y, z)
        platform = _te_bits(y[:-1], x[:-1], x[1:])
        independent = _te_bits_independent(y[:-1], x[:-1], x[1:])

        d_plat, d_ind = abs(got - platform), abs(got - independent)
        ok = d_plat < TOL and d_ind < TOL
        failures += not ok
        print(f"  trial {trial}: cond={got:+.12f}  platform delta={d_plat:.2e}  "
              f"independent delta={d_ind:.2e}  {'MATCH' if ok else 'MISMATCH'}")

    print()
    print("=== 2. Non-constant Z against a second joint encoding ===")
    for n_blocks in (2, 8, 13, 64):
        x = rng.integers(0, 2, n)
        y = rng.integers(0, 2, n)
        z = np.repeat(np.arange(n_blocks), n // n_blocks + 1)[:n]

        got = _conditional_te(x, y, z)
        ref = _direct_conditional_te(x, y, z)
        d = abs(got - ref)
        ok = d < 1e-10
        failures += not ok
        print(f"  {n_blocks:3d} blocks: cond={got:+.12f}  delta={d:.2e}  "
              f"{'MATCH' if ok else 'MISMATCH'}")

    print()
    print("=== 3. Known-answer cases ===")
    # A deterministic copy Y -> X at lag 1: T(Y->X) approaches H(Y) per symbol.
    y = rng.integers(0, 2, n)
    x = np.concatenate([[0], y[:-1]])
    z = np.zeros(n, dtype=np.int64)
    copy_te = _conditional_te(x, y, z)
    h_y = _entropy_mm(np.bincount(y, minlength=2))
    ok = abs(copy_te - h_y) < 0.02
    failures += not ok
    print(f"  deterministic copy: T={copy_te:.4f} bits vs H(source)={h_y:.4f} bits  "
          f"{'OK' if ok else 'FAIL'}")

    # Z d-separates. Two things make the naive version of this check worthless.
    # With an i.i.d. Z the unconditional value is already at the floor, so the
    # comparison is vacuous; a slow monotone drift is both the non-trivial case
    # and the one this paper is about. And the conditional value at 20 blocks has
    # a standard deviation of roughly 0.0018 bits, so a threshold applied to a
    # single draw tests the seed rather than the routine. The reference is
    # therefore the estimator's own floor, measured on non-drifting data with the
    # same block count, and both sides are averaged over repetitions.
    n_blocks, reps = 20, 40
    z = np.repeat(np.arange(n_blocks), n // n_blocks)[:n]
    drifting_p = 0.10 + 0.80 * (z / (n_blocks - 1.0))
    flat_p = np.full(n, 0.5)

    def sample(p_series, seed):
        r = np.random.default_rng(seed)
        x = (r.random(n) < p_series).astype(np.int64)
        y = (r.random(n) < p_series).astype(np.int64)
        return (_conditional_te(x, y, np.zeros(n, dtype=np.int64)),
                _conditional_te(x, y, z))

    drift = np.array([sample(drifting_p, 1000 + s) for s in range(reps)])
    floor = np.array([sample(flat_p, 1000 + s) for s in range(reps)])
    d_uncond, d_cond = drift[:, 0].mean(), drift[:, 1].mean()
    f_cond, f_sd = floor[:, 1].mean(), floor[:, 1].std()

    # The drift must be visible without conditioning, and conditioning must bring
    # it back inside two standard deviations of the floor.
    ok = d_uncond > 0.01 and abs(d_cond - f_cond) < 2 * f_sd
    failures += not ok
    print(f"  Z d-separates X,Y under a shared drift ({reps} reps, {n_blocks} blocks):")
    print(f"    unconditional {d_uncond:+.5f} -> conditional {d_cond:+.5f} bits; "
          f"floor {f_cond:+.5f} (sd {f_sd:.5f})  {'OK' if ok else 'FAIL'}")

    print()
    if failures:
        print(f"FAILURES: {failures}")
        sys.exit(1)
    print("All checks passed: the routine behind the recommendation agrees with the")
    print("platform routine, with an independently written one, and with a second")
    print("joint encoding under genuine conditioning.")


if __name__ == "__main__":
    main()
