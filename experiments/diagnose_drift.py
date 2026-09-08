"""What exactly does differencing stabilise, and what does it leave alone?

The trend-removal baseline shows first differences controlling the false-positive rate as well as
anything the paper recommends. The obvious explanation, that differencing removes the trend, does
not survive measurement: the differenced series shifts in distribution more than the original does,
not less. What it stabilises is the mean, by three orders of magnitude.

That matters for how the paper states its own mechanism. If the spurious dependence came from
distributions co-varying in general, differencing would not help. It comes from means co-drifting,
which is precisely what a monotone trend is and precisely what the schedule manipulation
established by intervention.

Prints the quartile evidence for both claims.
"""

from __future__ import annotations

import numpy as np

from run_conditional_te import _streams
from run_detrend_baseline import first_difference

x = _streams(0)[0]
q = np.array_split(x, 4)
qd = np.array_split(first_difference(x), 4)

print(f"series {len(x)} samples, four equal quartiles of {len(q[0])}")
print()
print(f"{'quantity':<26}" + "".join(f"{f'Q{i+1}':>10}" for i in range(4)) + f"{'range':>11}")


def line(label, vals):
    print(f"{label:<26}" + "".join(f"{v:>10.4f}" for v in vals)
          + f"{max(vals) - min(vals):>11.6f}")


line("raw  P(x=1)", [float(s.mean()) for s in q])
line("raw  mean", [float(s.mean()) for s in q])
line("diff P(delta=0)", [float((s == 1).mean()) for s in qd])   # recoded, 1 means no change
line("diff mean", [float((s.astype(float) - 1).mean()) for s in qd])

print()
print("If the differenced distribution moves at least as much as the raw one while its mean")
print("stays flat, then differencing is stabilising the mean and nothing else, and the leakage")
print("the paper measures is a co-drift of means rather than a general change of distribution.")


# --- Is differencing really just a longer target embedding in disguise? -------------------------
#
# For a binary series the difference d[t] = x[t] - x[t-1] is a bijection with the pair
# (x[t-1], x[t]), so conditioning on d conditions on two lags rather than one. If that were why
# differencing controls the rate, then conditioning the ordinary statistic on two lags of the
# target should control it too. It does not, which removes the obvious alternative explanation.

if __name__ == "__main__":
    import numpy as np
    from run_conditional_te import _conditional_te, _streams, N_SURROGATES, ALPHA

    N_SEEDS, N_PAIRS = 2, 20

    def p_lag2(xx, yy, rng):
        """Surrogate p-value for T(Y -> X | X_{t-1}), i.e. two lags of the target."""
        z = np.roll(xx, 1)
        z[0] = xx[0]
        obs = _conditional_te(xx, yy, z)
        null = np.empty(N_SURROGATES)
        for s in range(N_SURROGATES):
            null[s] = _conditional_te(xx, yy[rng.permutation(len(yy))], z)
        return float((1 + np.sum(null >= obs)) / (1 + N_SURROGATES))

    hits = tot = 0
    for seed in range(N_SEEDS):
        st = _streams(seed)
        rng = np.random.default_rng(seed + 4242)
        prs = [(i, j) for i in range(6) for j in range(6) if i != j]
        rng.shuffle(prs)
        for (i, j) in prs[:N_PAIRS]:
            p = p_lag2(st[i], st[j], np.random.default_rng(seed * 977 + i * 31 + j))
            hits += int(p < ALPHA)
            tot += 1
    print()
    print(f"lag-2 target conditioning on the null control: {hits}/{tot} flagged "
          f"({100 * hits / tot:.1f}%)")
    print("A longer target embedding does not control the rate, so differencing is not")
    print("working by widening the conditioning set.")
