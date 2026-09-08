"""Is the stationarity diagnosis separable from the marginal entropy of the same series?

Section IV reports four correlations and a partial correlation from this analysis. They were
computed once through an inline command: the summary JSON records its own provenance as
`script = -c`, no released file produced it, and the per-seed inputs were never stored, so the
passage could not be reproduced from the artifacts. This script is that missing file. It
recomputes the marginal action entropy per seed, takes the stationarity fraction and the
late-window false-positive rate from the stored per-seed record, and writes both the inputs and
the correlations so the next check needs no rerun.

The confound is real and the paper says so: entropy is the stronger univariate predictor, and the
question is only whether the stationarity association survives partialling it out.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
_GAMEBRAINS_PARENT = HERE.parents[2] / "gametheoretic platform"
if str(_GAMEBRAINS_PARENT) not in sys.path:
    sys.path.insert(0, str(_GAMEBRAINS_PARENT))

from run_conditional_te import _entropy_mm                       # noqa: E402
from run_surrogate_comparison import _congestion_streams         # noqa: E402

N_SEEDS = 40
BURN_IN = 8000
OUT = HERE / "results"


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Pearson correlation of x and y with z partialled out, and its two-sided p-value."""
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r, _ = stats.pearsonr(rx, ry)
    n = len(x)
    df = n - 3
    t = r * np.sqrt(df / max(1e-15, 1 - r * r))
    return float(r), float(2 * stats.t.sf(abs(t), df))


def main() -> None:
    seed_level = json.loads((OUT / "stationarity_vs_fpr.json").read_text(encoding="utf-8"))
    cong = seed_level["seed_level"]["congestion"]
    kpss_fraction = np.array(cong["stationary_fraction"][:N_SEEDS], dtype=float)
    fpr = np.array(cong["late_fpr"][:N_SEEDS], dtype=float)

    entropy = np.empty(N_SEEDS)
    for seed in range(N_SEEDS):
        streams = _congestion_streams(seed, BURN_IN)
        per_series = [_entropy_mm(np.bincount(np.asarray(s), minlength=2)) for s in streams]
        entropy[seed] = float(np.mean(per_series))
        print(f"  [seed {seed}] mean marginal entropy {entropy[seed]:.4f} bits", flush=True)

    corr = {
        "kpss_fraction_vs_fpr": list(stats.pearsonr(kpss_fraction, fpr)),
        "marginal_entropy_vs_fpr": list(stats.pearsonr(entropy, fpr)),
        "marginal_entropy_vs_kpss_fraction": list(stats.pearsonr(entropy, kpss_fraction)),
        "partial_kpss_vs_fpr_controlling_entropy": list(
            partial_corr(kpss_fraction, fpr, entropy)),
    }
    payload = {
        "description": "Is the stationarity diagnosis of the congestion residual separable from "
                       "the marginal action entropy of the same series, which is a confound "
                       "because both govern the permutation test?",
        "game": "congestion", "window": "post_transient", "burn_in": BURN_IN,
        "n_seeds": N_SEEDS,
        "per_seed": {"marginal_entropy_bits": entropy.tolist(),
                     "kpss_stationary_fraction": kpss_fraction.tolist(),
                     "late_window_fpr": fpr.tolist()},
        "correlations": {k: [float(v[0]), float(v[1])] for k, v in corr.items()},
    }
    path = OUT / "entropy_confound_summary.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print()
    for k, v in payload["correlations"].items():
        print(f"  {k:46s} r = {v[0]:+.4f}  p = {v[1]:.4g}")
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()
