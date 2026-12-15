"""Measure real model complexity and inference cost.

Every number here is measured on this machine, not quoted: parameter counts by
introspection, and per-sample inference latency by timing the actual ``scores``
call over the test partition.  The point of the table these feed is to make the
cost side of the beam-management trade-off concrete, so nothing is estimated.

    python measure_complexity.py --data-root <dir with scenario36..39.csv>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
import models as M        # noqa: E402
from run_all import subset, H_MAIN   # noqa: E402

RES = pathlib.Path(__file__).parent / "results"


def torch_params(net):
    return int(sum(p.numel() for p in net.parameters()))


def rf_size(est):
    """Total node count across the forest -- the honest size proxy for a tree
    ensemble, which has no weight vector."""
    return int(sum(t.tree_.node_count for t in est.estimators_))


def time_scores(fn, reps, n):
    """Median per-sample latency (ms) over ``reps`` timed calls."""
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) / n * 1e3)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)

    # Train each model once on S36 at the main horizon, then time inference on
    # its test partition.  S36 is representative; complexity is data-independent.
    ds = D.assemble(args.data_root, scenarios=(36,), horizon=H_MAIN)
    d = ds[36]
    m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=args.seed)
    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
    n = len(te["y_b"])

    rows = []

    # ---- persistence (no parameters) -------------------------------------
    p = M.Persistence().fit(tr["X"], tr["y_b"], tr["meta"])
    rows.append(dict(model="Persistence", params=0, kind="rule",
                     latency_ms=time_scores(
                         lambda: p.scores(te["X"], te["meta"]), args.reps, n)))

    # ---- AoA LUT ---------------------------------------------------------
    lut = M.AoALUT()
    lut.fit(tr["X"], tr["y_b"], tr["meta"], bearing_tr=tr["meta"]["bearing_t"])
    rows.append(dict(model="AoA LUT", params=int(lut.table.size), kind="table",
                     latency_ms=time_scores(
                         lambda: lut.scores(te["X"], te["meta"],
                                            bearing=te["meta"]["bearing_t"]),
                         args.reps, n)))

    # ---- residual random forest -----------------------------------------
    rf = M.make_rf_residual(args.seed).fit(
        tr["X"], tr["y_b"], tr["meta"], y_a=tr["y_a"], y_i=tr["y_i"])
    rf_nodes = rf_size(rf.face_est) + rf_size(rf.delta_est)
    rows.append(dict(model="Random forest (residual)", params=rf_nodes, kind="nodes",
                     latency_ms=time_scores(
                         lambda: rf.scores(te["X"], te["meta"]), args.reps, n)))

    # ---- single-task MLP -------------------------------------------------
    st = M.MLPSingle(seed=args.seed).fit(
        tr["X"], tr["y_b"], tr["meta"], Xva=va["X"], yva=va["y_b"])
    rows.append(dict(model="MLP single task", params=torch_params(st.net),
                     kind="weights",
                     latency_ms=time_scores(
                         lambda: st.scores(te["X"], te["meta"]), args.reps, n)))

    # ---- factorised residual MLP ----------------------------------------
    mtl = M.MTLFactorised(seed=args.seed).fit(
        tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
        i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
    rows.append(dict(model="MTL factorised (ours)", params=torch_params(mtl.net),
                     kind="weights",
                     latency_ms=time_scores(
                         lambda: mtl.scores(te["X"], te["meta"]), args.reps, n)))

    # ---- factorised residual GRU ----------------------------------------
    cfg = json.loads((RES / "gru_config.json").read_text())
    gru = M.GRUFactorised(d["names"], seed=args.seed, hidden=cfg["hidden"],
                          lr=cfg["lr"]).fit(
        tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
        i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
    rows.append(dict(model="GRU factorised", params=torch_params(gru.net),
                     kind="weights",
                     latency_ms=time_scores(
                         lambda: gru.scores(te["X"], te["meta"]), args.reps, n)))

    plat = f"{sys.platform}, {D.np.__name__} inference on CPU"
    out = dict(n_test=n, n_features=int(tr["X"].shape[1]), platform=plat,
               rows=rows)
    (RES / "complexity.json").write_text(json.dumps(out, indent=2))

    print(f"test samples {n}, features {tr['X'].shape[1]}")
    for r in rows:
        print(f"  {r['model']:22s} {r['params']:>10,d} {r['kind']:8s} "
              f"{r['latency_ms']:.4f} ms/sample")


if __name__ == "__main__":
    main()
