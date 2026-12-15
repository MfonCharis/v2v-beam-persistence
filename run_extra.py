"""Supplementary experiments: feature-group ablation and stratified breakdowns.

These answer questions the headline table cannot:

ablation    which feature group carries the predictability -- geometry from GPS,
            the receiver's own beam history, or the measured per-face powers
speed       does the margin over persistence depend on relative speed
range       does it depend on inter-vehicle separation
mcnemar     is the margin statistically significant per scenario, paired by sample

    python run_extra.py --data-root <dir with scenario36..39.csv>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
import models as M        # noqa: E402
import phy as PHY         # noqa: E402
from run_all import subset, evaluate, H_MAIN   # noqa: E402

RES = pathlib.Path(__file__).parent / "results"

# Feature groups, matched against the generated feature names.
GROUPS = {
    "geometry": ("range", "bear", "bearing_rate", "range_rate", "speed_rx",
                 "east", "north"),
    "history": ("inbeam", "arr", "beam_drift", "inbeam_drift"),
    "power": ("logP", "face_margin_log", "logPmin"),
}


def group_mask(names, keep):
    """Columns belonging to any of the named groups."""
    pref = tuple(p for g in keep for p in GROUPS[g])
    return np.array([n.startswith(pref) for n in names])


def fit_residual_rf(tr, va, seed, cols=None):
    X = tr["X"] if cols is None else tr["X"][:, cols]
    mdl = M.make_rf_residual(seed)
    mdl.fit(X, tr["y_b"], tr["meta"], y_a=tr["y_a"], y_i=tr["y_i"])
    return mdl


def score_sub(mdl, split, cols=None):
    X = split["X"] if cols is None else split["X"][:, cols]
    return mdl.scores(X, split["meta"])


def mcnemar(a_correct, b_correct):
    """Exact-ish McNemar on paired binary outcomes; returns (b01, b10, p)."""
    from scipy import stats
    b01 = int(np.sum(~a_correct & b_correct))
    b10 = int(np.sum(a_correct & ~b_correct))
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    p = float(stats.binomtest(b10, n, 0.5).pvalue)
    return b01, b10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    seeds = list(range(args.seeds))
    t0 = time.time()

    ds = D.assemble(args.data_root, horizon=H_MAIN)
    names = ds[36]["names"]
    sigma2 = {s: PHY.noise_floor(d["meta"]["P_next"], d["meta"]["Pmin_next"])
              for s, d in ds.items()}

    abl, strat, mc = [], [], []

    combos = [("geometry",), ("history",), ("power",),
              ("geometry", "history"), ("history", "power"),
              ("geometry", "history", "power")]

    for s, d in ds.items():
        for seed in seeds:
            m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
            tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)

            pers = M.Persistence().fit(tr["X"], tr["y_b"], tr["meta"])
            sc_p = pers.scores(te["X"], te["meta"])
            p_correct = sc_p.argmax(1) == te["y_b"]

            # ---- feature-group ablation --------------------------------
            for combo in combos:
                cols = group_mask(names, combo)
                mdl = fit_residual_rf(tr, va, seed, cols)
                sc = score_sub(mdl, te, cols)
                r = evaluate(sc, te, sigma2[s])
                r.update(groups="+".join(combo), n_features=int(cols.sum()),
                         scenario=s, seed=seed)
                abl.append(r)

            # ---- full model, used for stratification and significance ---
            mdl = fit_residual_rf(tr, va, seed)
            sc = score_sub(mdl, te)
            m_correct = sc.argmax(1) == te["y_b"]

            if seed == 0:
                b01, b10, p = mcnemar(p_correct, m_correct)
                mc.append(dict(scenario=s, n=int(len(te["y_b"])),
                               model_only=b01, pers_only=b10, p_value=p,
                               pers_acc=float(p_correct.mean()),
                               model_acc=float(m_correct.mean())))

            # ---- stratified margins ------------------------------------
            spd = te["meta"]["speed"]
            rng = te["meta"]["rng"]
            for var, vals, edges in (("speed", spd, [0, 3, 8, 15, 1e9]),
                                     ("range", rng, [0, 15, 30, 60, 1e9])):
                for i in range(len(edges) - 1):
                    m = (vals >= edges[i]) & (vals < edges[i + 1])
                    if m.sum() < 200:
                        continue
                    strat.append(dict(
                        scenario=s, seed=seed, var=var, bucket=i,
                        lo=edges[i], hi=edges[i + 1], n=int(m.sum()),
                        pers=float(p_correct[m].mean()),
                        model=float(m_correct[m].mean()),
                        margin=float(m_correct[m].mean() - p_correct[m].mean())))
        print(f"  S{s} done ({time.time()-t0:.0f}s)")

    pd.DataFrame(abl).to_csv(RES / "ablation.csv", index=False)
    pd.DataFrame(strat).to_csv(RES / "stratified.csv", index=False)
    pd.DataFrame(mc).to_csv(RES / "mcnemar.csv", index=False)
    print(f"\nwrote ablation.csv, stratified.csv, mcnemar.csv "
          f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
