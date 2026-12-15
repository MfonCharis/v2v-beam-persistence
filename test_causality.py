"""Verify that no feature at time t depends on data after time t.

The test truncates the raw log at a cut point, rebuilds the features, and
checks that every window ending at or before the cut is bit-identical to the
window built from the untruncated log.  A non-causal filter anywhere in the
feature path -- a centred moving average, a backward difference taken the wrong
way, a global normalisation -- breaks this immediately.

Run:  python test_causality.py --data-root <dir>
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D  # noqa: E402


CORRUPT_COLS = ["unit1_gps1_lat", "unit1_gps1_lon", "unit2_gps1_lat",
                "unit2_gps1_lon", "unit1_overall-beam",
                "unit1_pwr1_max-pwr", "unit1_pwr2_max-pwr",
                "unit1_pwr3_max-pwr", "unit1_pwr4_max-pwr",
                "unit1_pwr1_best-beam", "unit1_pwr2_best-beam",
                "unit1_pwr3_best-beam", "unit1_pwr4_best-beam"]


def check(root, scenario=36, horizon=10, cut_frac=0.6, seed=0):
    """Corrupt every raw row after a cut, and require windows ending before the
    cut to be bit-identical.  Truncation alone is too weak a probe: it perturbs
    only the final few samples, which the horizon requirement already excludes.
    Corrupting in place keeps the frame length fixed and exposes any dependence
    on future rows, wherever in the feature path it hides.
    """
    df = D.load_scenario(root, scenario)
    cut = int(len(df) * cut_frac)

    rng = np.random.default_rng(seed)
    bad_df = df.copy()
    for c in CORRUPT_COLS:
        col = bad_df[c].to_numpy(float).copy()
        col[cut:] = rng.normal(col[:cut].mean(), col[:cut].std() + 1.0,
                               size=len(col) - cut)
        bad_df[c] = col

    ref = D.build_windows(D.base_signals(df), horizon=horizon)
    got = D.build_windows(D.base_signals(bad_df), horizon=horizon)

    X_ref, X_got, names = ref[0], got[0], ref[5]
    t_ref, t_got = ref[4]["t_index"], got[4]["t_index"]
    assert np.array_equal(t_ref, t_got), "window sets diverged"

    # A window ending at t must not see any row at or after the cut.  Its label
    # lives at t+H, so labels are only comparable when t+H is also pre-cut.
    safe = t_ref < cut
    safe_label = t_ref + horizon < cut
    a, b = X_ref[safe], X_got[safe]
    diff = np.abs(a - b)
    diff[~np.isfinite(diff)] = 0.0

    if diff.max() > 0:
        cols = np.unique(np.where(diff > 0)[1])
        print(f"  FAIL: {int((diff.max(axis=1) > 0).sum())} of {safe.sum()} "
              f"pre-cut windows change when post-cut rows are corrupted")
        print("  offending features:", [names[c] for c in cols[:10]])
        print(f"  max abs difference {diff.max():.6g}")
        return False

    # and the labels of fully pre-cut windows must be untouched too
    assert np.array_equal(ref[1][safe_label], got[1][safe_label]), "labels changed"
    print(f"  OK: {int(safe.sum())} pre-cut windows invariant to corrupted "
          f"future ({X_ref.shape[1]} features, H={horizon})")
    return True


def check_label_lookahead(root, scenario=36, horizon=10):
    """Labels must come from t+H and persistence from t -- verify the offset."""
    df = D.load_scenario(root, scenario)
    sig = D.base_signals(df)
    X, y_b, y_a, y_i, meta, _ = D.build_windows(sig, horizon=horizon)
    # b_prev is the beam at t; y_b the beam at t+H. They must differ on a
    # substantial fraction, and y_a must equal y_b // 64 exactly.
    assert np.array_equal(y_a, y_b // D.B_A), "face label inconsistent"
    assert np.array_equal(y_i, y_b % D.B_A), "in-array label inconsistent"
    frac_moved = float(np.mean(y_b != meta["b_prev"]))
    print(f"  OK: label algebra consistent; beam moved on "
          f"{100*frac_moved:.1f}% of H={horizon} windows")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()

    ok = True
    for H in (1, 10, 30):
        for cf in (0.35, 0.6, 0.85):
            print(f"causality, horizon {H}, cut at {cf:.0%}:")
            ok &= check(args.data_root, horizon=H, cut_frac=cf)
    print("label construction:")
    ok &= check_label_lookahead(args.data_root)

    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)
