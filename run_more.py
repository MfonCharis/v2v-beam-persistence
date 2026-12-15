"""Three further experiments, each answering a question a reviewer is likely to ask.

learncurve  Does more training data close the gap to persistence?
            The strongest learned model is retrained on 10, 25, 50 and 100 % of the
            training sequences (validation and test unchanged).
window      Does a longer history window help?
            Window length T_x in {1, 3, 5, 10} samples, paired with persistence on
            the same windows.
confidence  Can the model's confidence decide how many beams to probe?
            Top-1 calibration, and an adaptive budget that probes the smallest set
            of beams whose predicted probability reaches a target, compared with a
            fixed top-K budget and with persistence's neighbourhood list.

All at the 1.0 s horizon with the same sequence-disjoint splits as the main study.
The model is the strongest learned model under the paper's selection rule; the
residual MLP is included in the confidence study as a second, differently
calibrated model.

    python run_more.py --data-root <dir> [--stage all|learncurve|window|confidence]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
import models as M        # noqa: E402
import registry as R      # noqa: E402
from run_all import subset, H_MAIN  # noqa: E402

RES = pathlib.Path(__file__).parent / "results"
SEEDS = (0, 1, 2)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
KMAX = 32


def strongest():
    w = pd.read_csv(RES / "within.csv")
    pooled = w.groupby(["model", "seed"])["top1"].mean().groupby("model").mean()
    return R.strongest_learned(pooled.to_dict())


def fit(name, tr, va, seed):
    if name == "Random forest (residual)":
        return M.make_rf_residual(seed).fit(tr["X"], tr["y_b"], tr["meta"],
                                            y_a=tr["y_a"], y_i=tr["y_i"])
    if name == "MTL factorised (ours)":
        return M.MTLFactorised(seed=seed).fit(
            tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
            i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
    raise ValueError(f"no fitter for {name}")


def top1(sc, y):
    return float(np.mean(sc.argmax(1) == y))


def rank_of_truth(sc, y):
    """0-based rank of the true beam in each sample's score ordering."""
    order = np.argsort(-sc, axis=1, kind="stable")
    return np.argmax(order == y[:, None], axis=1)


def learncurve(root, model, t0):
    rows = []
    ds = D.assemble(root, horizon=H_MAIN)
    for s, d in ds.items():
        for seed in SEEDS:
            m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
            te, va = subset(d, m_te), subset(d, m_va)
            pers = top1(M.Persistence().scores(te["X"], te["meta"]), te["y_b"])
            seqs = np.unique(d["meta"]["seq"][m_tr])
            rng = np.random.default_rng(seed)
            order = rng.permutation(seqs)
            for frac in (0.1, 0.25, 0.5, 1.0):
                keep = set(order[:max(1, int(round(frac * len(order))))])
                m_sub = m_tr & np.isin(d["meta"]["seq"], list(keep))
                mdl = fit(model, subset(d, m_sub), va, seed)
                acc = top1(mdl.scores(te["X"], te["meta"]), te["y_b"])
                rows.append(dict(scenario=s, seed=seed, frac=frac,
                                 n_train=int(m_sub.sum()), model_top1=acc,
                                 pers_top1=pers, margin=acc - pers))
            print(f"  learncurve S{s} seed{seed} {time.time()-t0:5.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(RES / "learncurve.csv", index=False)


def window(root, model, t0):
    rows = []
    for tx in (1, 3, 5, 10):
        ds = D.assemble(root, horizon=H_MAIN, t_x=tx)
        for s, d in ds.items():
            for seed in SEEDS:
                m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
                tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
                pers = top1(M.Persistence().scores(te["X"], te["meta"]), te["y_b"])
                acc = top1(fit(model, tr, va, seed).scores(te["X"], te["meta"]),
                           te["y_b"])
                rows.append(dict(t_x=tx, scenario=s, seed=seed,
                                 n_features=int(d["X"].shape[1]), model_top1=acc,
                                 pers_top1=pers, margin=acc - pers))
        print(f"  window T_x={tx} done {time.time()-t0:5.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(RES / "window.csv", index=False)


def confidence(root, model, t0):
    models = [model] + [n for n in R.residual() if n != model
                        and n == "MTL factorised (ours)"]
    adapt, fixed, calib = [], [], []
    ds = D.assemble(root, horizon=H_MAIN)
    for s, d in ds.items():
        for seed in SEEDS:
            m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
            tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
            y = te["y_b"]
            pers_rank = rank_of_truth(M.Persistence().scores(te["X"], te["meta"]), y)
            for k in range(1, KMAX + 1):
                fixed.append(dict(model=R.reference(), scenario=s, seed=seed, k=k,
                                  hit=float(np.mean(pers_rank < k))))
            for name in models:
                sc = fit(name, tr, va, seed).scores(te["X"], te["meta"])
                p = sc / sc.sum(1, keepdims=True)
                rk = rank_of_truth(p, y)
                for k in range(1, KMAX + 1):
                    fixed.append(dict(model=name, scenario=s, seed=seed, k=k,
                                      hit=float(np.mean(rk < k))))
                ps = -np.sort(-p, axis=1)
                cum = np.cumsum(ps, axis=1)
                for tau in TAUS:
                    kk = np.minimum(np.argmax(cum >= tau, axis=1) + 1, KMAX)
                    adapt.append(dict(model=name, scenario=s, seed=seed, tau=tau,
                                      mean_k=float(kk.mean()),
                                      hit=float(np.mean(rk < kk))))
                conf, correct = ps[:, 0], (p.argmax(1) == y)
                edges = np.linspace(0, 1, 11)
                for lo, hi in zip(edges[:-1], edges[1:]):
                    msk = (conf > lo) & (conf <= hi)
                    if msk.sum():
                        calib.append(dict(model=name, scenario=s, seed=seed,
                                          lo=lo, hi=hi, n=int(msk.sum()),
                                          conf=float(conf[msk].mean()),
                                          acc=float(correct[msk].mean())))
            print(f"  confidence S{s} seed{seed} {time.time()-t0:5.0f}s", flush=True)
    pd.DataFrame(adapt).to_csv(RES / "adaptive.csv", index=False)
    pd.DataFrame(fixed).to_csv(RES / "fixedk.csv", index=False)
    pd.DataFrame(calib).to_csv(RES / "calibration.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["all", "learncurve", "window", "confidence"])
    args = ap.parse_args()
    model = strongest()
    print(f"strongest learned model: {model}")
    t0 = time.time()
    for name, fn in (("learncurve", learncurve), ("window", window),
                     ("confidence", confidence)):
        if args.stage in ("all", name):
            fn(args.data_root, model, t0)
    print(f"finished in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
