"""Check the probed-power bounds against cases where the truth is known.

Random full power vectors are drawn for four faces of 64 beams. Only what the
dataset would report (per-face max, min and argmax) is passed to the bound code,
and the true strongest probed power is checked to lie inside the bounds. The
test also confirms the bounds are tight: a power vector consistent with the
report is constructed that reaches each end.

    python test_bounds.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
from phy import _probed_power_bounds  # noqa: E402

A, BA = 4, 64
rng = np.random.default_rng(0)
N, K = 20000, 6

P = rng.lognormal(-6, 2, size=(N, A, BA))
pmax, pmin, argmax = P.max(2), P.min(2), P.argmax(2)
best_face = pmax.argmax(1)
y_b = best_face * BA + argmax[np.arange(N), best_face]

# probed sets: random beams, sometimes including a face's best or the overall best
S = rng.integers(0, A * BA, size=(N, K))
force = rng.random(N) < 0.3
S[force, 0] = (rng.integers(0, A, size=force.sum()) * BA
               + argmax[force, rng.integers(0, A, size=force.sum())])

true = P.reshape(N, -1)[np.arange(N)[:, None], S].max(1)
lo, up, _ = _probed_power_bounds(S, y_b, pmax, pmin, argmax)
old_lo, _, _ = _probed_power_bounds(S, y_b, pmax, pmin, None)

ok_contain = np.all((lo <= true + 1e-15) & (true <= up + 1e-15))
ok_tighter = np.all(lo >= old_lo - 1e-15)
print(f"bounds contain the truth on all {N} samples: {ok_contain}")
print(f"new lower bound never looser than old: {ok_tighter}; "
      f"strictly tighter on {np.mean(lo > old_lo + 1e-15):.1%} of samples")


def attains(i, which):
    """Build a power vector consistent with the report whose strongest probed
    power equals the lower (or approaches the upper) bound for sample i."""
    Q = np.empty((A, BA))
    probed = set(S[i])
    for a in range(A):
        Q[a] = pmin[i, a]
        Q[a, argmax[i, a]] = pmax[i, a]
        for j in range(BA):
            b = a * BA + j
            if j != argmax[i, a] and b in probed:
                Q[a, j] = pmin[i, a] if which == "lo" else pmax[i, a] * (1 - 1e-12)
        # the report also requires some beam to equal the minimum
        free = [j for j in range(BA) if j != argmax[i, a]]
        if (Q[a, free] > pmin[i, a]).all():
            Q[a, free[-1]] = pmin[i, a]
    return Q.reshape(-1)[S[i]].max()


bad = 0
for i in rng.choice(N, 300, replace=False):
    if not np.isclose(attains(i, "lo"), lo[i], rtol=1e-9):
        bad += 1
    if not np.isclose(attains(i, "up"), up[i], rtol=1e-9):
        bad += 1
print(f"tightness: both ends reached on 300 samples, failures = {bad}")
sys.exit(0 if ok_contain and ok_tighter and bad == 0 else 1)
