"""Why does subtracting a moving average make the leakage worse rather than better?

The detrended arm of run_detrend_baseline.py flags every null-control pair, which is the same
rate as doing nothing at all. That is surprising enough to need a mechanism before it is reported,
so this checks the obvious candidate.

Subtracting a local mean from a binary series does not produce a continuous residual in any useful
sense. At each round the residual can take exactly two values, 1 - m(t) or -m(t), where m(t) is the
smooth local mean. Both branches are strictly monotone functions of m(t), so the residual's
numerical value identifies the local mean, and the local mean identifies position in the run. The
residual therefore encodes training time more explicitly than the binary series it came from, and
two such residuals share that encoding.

Prints the evidence for that account.
"""

from __future__ import annotations

import numpy as np

from run_detrend_baseline import MA_WINDOW, moving_average
from run_conditional_te import _streams

x, y = _streams(0)[0], _streams(0)[1]
rx = x.astype(float) - moving_average(x)
ry = y.astype(float) - moving_average(y)
mx = moving_average(x)
t = np.arange(len(x), dtype=float)

print(f"window {MA_WINDOW}, series length {len(x)}")
print()

print("1. Does the residual still take only two values at each round?")
lo = rx[x == 0]
hi = rx[x == 1]
print(f"   where x=0 the residual is -m(t):  range [{lo.min():.4f}, {lo.max():.4f}]")
print(f"   where x=1 the residual is 1-m(t): range [{hi.min():.4f}, {hi.max():.4f}]")
print(f"   the two branches overlap: {'no' if lo.max() < hi.min() else 'yes'}")
print()

print("2. Does the residual's value reveal position in the run?")
print(f"   |corr(residual, t)| where x=0 : {abs(np.corrcoef(rx[x == 0], t[x == 0])[0, 1]):.4f}")
print(f"   |corr(residual, t)| where x=1 : {abs(np.corrcoef(rx[x == 1], t[x == 1])[0, 1]):.4f}")
print(f"   |corr(local mean, t)|         : {abs(np.corrcoef(mx, t)[0, 1]):.4f}")
print()

print("3. Do two independent residuals track each other more than the raw series do?")
print(f"   |corr| raw binary series      : {abs(np.corrcoef(x.astype(float), y.astype(float))[0, 1]):.4f}")
print(f"   |corr| detrended residuals    : {abs(np.corrcoef(rx, ry)[0, 1]):.4f}")
print(f"   |corr| of the two local means : {abs(np.corrcoef(mx, moving_average(y))[0, 1]):.4f}")
print()
print("If the residual branches do not overlap and each tracks t, then the residual encodes")
print("training time in its magnitude, which is the very thing the detrending was meant to remove.")
