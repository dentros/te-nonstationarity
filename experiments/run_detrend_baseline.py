"""Why not just difference the series, or detrend it?

Removing a trend before analysis is the first thing anyone working with time series would try, and
the paper tests two surrogate constructions and a conditioning scheme without testing that. This
supplies the baseline.

Three cautions shaped the design, and the first two are traps we walked into before measuring.

**Re-binarised detrending does nothing at all.** Subtracting a local mean from a binary series and
thresholding the residual at zero returns the original series exactly. For binary x and a local
mean m strictly inside (0,1): where x = 1 the residual 1 - m is positive, and where x = 0 the
residual -m is negative, so the sign pattern is x itself. Measured on our own data, a
375-round moving-average detrend followed by re-binarisation differs from the input in 0 of 12,000
samples. Reported as a transform it would look like evidence that detrending fails, when no
detrending has occurred. The same applies more weakly to subtracting a fitted line: it changes
2,834 of 12,000 samples, but almost all of them are where the fitted line leaves [0,1], which is a
property of the fit rather than of any trend.

**Differencing changes the estimand.** T(dY -> dX) is not T(Y -> X). It has its own null
hypothesis, and comparing its false-positive rate against the same nominal level is only
meaningful once that is said out loud. It is reported here because a reader will ask for it, with
the caveat attached rather than hidden.

**Genuine detrending has to keep the residual continuous**, which means changing estimator as well
as data. The continuous arm subtracts a moving average and estimates transfer entropy with the
same Kraskov-Stoegbauer-Grassberger scheme used in the continuous-action experiment, so it is a
real trend removal at the cost of a second change to the pipeline.

Taken together these are the substantive answer to "why not just np.diff": every trend-removal
route either fails to remove the trend, changes the quantity being estimated, or changes the
estimator. Conditioning leaves the series and the estimand alone.

Writes results/detrend_baseline_summary.json.

Run with the GameBrains venv interpreter, from this directory:
    "<...>/gamebrains/.venv/Scripts/python.exe" run_detrend_baseline.py [n_seeds] [ksg_pairs]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from provenance import write_raw, write_summary
from run_conditional_te import _blocks, _conditional_te, _p_value, _streams

N_SEEDS_DEFAULT = 10
KSG_PAIRS_DEFAULT = 4          # the continuous arm is far more costly per pair
ROUNDS = 12000
BURN_IN = 8000
N_STREAMS = 6
N_PAIRS = 20
N_SURROGATES = 200
KSG_SURROGATES = 100
K_NEIGHBOURS = 4
MA_WINDOW = 375                # matches the 32-block partition of Section IV-F
N_BLOCKS = 32
ALPHA = 0.05

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def moving_average(x: np.ndarray, w: int = MA_WINDOW) -> np.ndarray:
    """Centred moving average, edge-padded so the output keeps the input length."""
    pad = np.pad(x.astype(float), (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")[:len(x)]


def first_difference(x: np.ndarray) -> np.ndarray:
    """x[t] - x[t-1], recoded to {0,1,2} so the plug-in estimator can index it.

    The alphabet grows from 2 symbols to 3, so the joint table behind the conditional entropies
    grows from 8 cells to 27 on the same sample. The Miller-Madow correction is doing more work
    here than anywhere else in the paper, which is worth keeping in mind when reading the rate.
    """
    return (np.diff(x.astype(np.int64), prepend=x[0]) + 1).astype(np.int64)


def _cmi_ksg(x, y, z, k: int = K_NEIGHBOURS) -> float:
    """I(X;Y|Z) by the conditional KSG estimator, max norm, returned in bits."""
    pts = np.column_stack([x, y, z]).astype(float)
    pts += 1e-10 * np.random.default_rng(0).standard_normal(pts.shape)
    eps = cKDTree(pts).query(pts, k=k + 1, p=np.inf)[0][:, k]

    def count(cols):
        tree = cKDTree(pts[:, cols])
        return tree.query_ball_point(pts[:, cols], eps - 1e-12, p=np.inf,
                                     return_length=True) - 1

    val = digamma(k) - np.mean(digamma(count([0, 2]) + 1)
                               + digamma(count([1, 2]) + 1)
                               - digamma(count([2]) + 1))
    return float(max(val, 0.0) / np.log(2))


def te_ksg(x: np.ndarray, y: np.ndarray) -> float:
    return _cmi_ksg(x[1:], y[:-1], x[:-1])


def ksg_p_value(x: np.ndarray, y: np.ndarray, rng) -> float:
    observed = te_ksg(x, y)
    null = np.empty(KSG_SURROGATES)
    for s in range(KSG_SURROGATES):
        null[s] = te_ksg(x, y[rng.permutation(len(y))])
    return float((1 + np.sum(null >= observed)) / (1 + KSG_SURROGATES))


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else N_SEEDS_DEFAULT
    ksg_pairs = int(sys.argv[2]) if len(sys.argv) > 2 else KSG_PAIRS_DEFAULT

    raw_path = OUT / "detrend_baseline_pairs.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    flat_full = np.zeros(ROUNDS, dtype=np.int64)
    flat_post = np.zeros(ROUNDS - BURN_IN, dtype=np.int64)
    z_blocks = _blocks(ROUNDS, N_BLOCKS)

    arms = ["raw", "post", "diff", "conditioned", "detrend_ksg"]
    hits = {a: 0 for a in arms}
    totals = {a: 0 for a in arms}

    for seed in range(n_seeds):
        t0 = time.time()
        streams = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        pairs = [(i, j) for i in range(N_STREAMS) for j in range(N_STREAMS) if i != j]
        rng.shuffle(pairs)
        pairs = pairs[:N_PAIRS]

        rows = []
        for idx, (i, j) in enumerate(pairs):
            x, y = streams[i], streams[j]
            seed_key = seed * 977 + i * 31 + j
            row = {"seed": seed, "source": j, "target": i}

            p = _p_value(x, y, flat_full, np.random.default_rng(seed_key))
            row["p_raw"] = p
            hits["raw"] += int(p < ALPHA); totals["raw"] += 1

            p = _p_value(x[BURN_IN:], y[BURN_IN:], flat_post, np.random.default_rng(seed_key))
            row["p_post"] = p
            hits["post"] += int(p < ALPHA); totals["post"] += 1

            dx, dy = first_difference(x), first_difference(y)
            p = _p_value(dx, dy, flat_full, np.random.default_rng(seed_key))
            row["p_diff"] = p
            hits["diff"] += int(p < ALPHA); totals["diff"] += 1

            p = _p_value(x, y, z_blocks, np.random.default_rng(seed_key))
            row["p_conditioned"] = p
            hits["conditioned"] += int(p < ALPHA); totals["conditioned"] += 1

            if idx < ksg_pairs:
                rx = x.astype(float) - moving_average(x)
                ry = y.astype(float) - moving_average(y)
                p = ksg_p_value(rx, ry, np.random.default_rng(seed_key))
                row["p_detrend_ksg"] = p
                hits["detrend_ksg"] += int(p < ALPHA); totals["detrend_ksg"] += 1

            rows.append(row)

        write_raw(raw_path, rows, append=True)
        print(f"[seed {seed}] {time.time() - t0:.0f}s  " + "  ".join(
            f"{a}:{hits[a]}/{totals[a]}" for a in arms), flush=True)

    results = {a: {"n_significant": hits[a], "n_pairs": totals[a],
                   "fraction": hits[a] / totals[a] if totals[a] else None,
                   "estimator": "KSG on continuous residual" if a == "detrend_ksg"
                                else "discrete plug-in, Miller-Madow",
                   "estimand": "T(dY -> dX)" if a == "diff" else "T(Y -> X)"}
               for a in arms}

    write_summary(OUT / "detrend_baseline_summary.json",
                  {"description": "Null-control false-positive rate under trend-removal "
                                  "baselines, against the paper's transient exclusion and block "
                                  "conditioning. Re-binarised detrending is excluded because it "
                                  "is the identity on binary data, verified at 0 of 12,000 "
                                  "samples changed.",
                   "seeds": list(range(n_seeds)), "rounds": ROUNDS, "burn_in": BURN_IN,
                   "alpha": ALPHA, "surrogates": N_SURROGATES,
                   "ksg_surrogates": KSG_SURROGATES, "ma_window": MA_WINDOW,
                   "n_blocks": N_BLOCKS, "results": results},
                  raw_file=raw_path)

    print(f"\n=== Trend-removal baselines on the null control, {n_seeds} seeds ===")
    print(f"{'arm':<14}{'rate':>9}{'n':>7}  estimand")
    for a in arms:
        r = results[a]
        if r["fraction"] is None:
            continue
        print(f"{a:<14}{r['fraction']:>8.1%}{r['n_pairs']:>7}  {r['estimand']}")
    print(f"\nWrote {OUT / 'detrend_baseline_summary.json'}")


if __name__ == "__main__":
    main()
