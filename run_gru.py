"""GRU baseline: the temporal model an ML reviewer would ask for.

Runs the recurrent factorised predictor through exactly the protocol used for
every other model (same windows, splits, seeds, metrics), and writes its rows to
separate files so the original results are never modified:

    results/gru_within.csv    1.0 s horizon, 5 seeds, 4 scenarios
    results/gru_horizon.csv   horizons 0.1-3.0 s, 5 seeds, 4 scenarios
    results/gru_cross.csv     train S36-S38, test S39, H = 1 and 10

    python run_gru.py --data-root <dir with scenario36..39.csv>
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
import models as M        # noqa: E402
import phy as PHY         # noqa: E402
from run_all import subset, concat, evaluate, HORIZONS, H_MAIN  # noqa: E402

RES = pathlib.Path(__file__).parent / "results"
NAME = "GRU factorised"


def gru_config():
    """Hyperparameters chosen on validation data by select_gru.py."""
    import json
    cfg = json.loads((RES / "gru_config.json").read_text())
    return dict(hidden=cfg["hidden"], lr=cfg["lr"])


def fit_gru(tr, va, names, seed):
    return M.GRUFactorised(names, seed=seed, **gru_config()).fit(
        tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
        i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["all", "main", "horizon", "cross"])
    args = ap.parse_args()
    t0 = time.time()

    def el():
        return f"{time.time() - t0:6.0f}s"

    ds1 = D.assemble(args.data_root, horizon=1)
    sigma2 = {s: PHY.noise_floor(d["meta"]["P_next"], d["meta"]["Pmin_next"])
              for s, d in ds1.items()}
    del ds1

    if args.stage in ("all", "main"):
        rows = []
        ds = D.assemble(args.data_root, horizon=H_MAIN)
        for s, d in ds.items():
            for seed in range(5):
                m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
                tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
                mdl = fit_gru(tr, va, d["names"], seed)
                r = evaluate(mdl.scores(te["X"], te["meta"]), te, sigma2[s])
                r.update(model=NAME, scenario=s, seed=seed, horizon=H_MAIN)
                rows.append(r)
                print(f"  main S{s} seed{seed} top1={r['top1']:.4f} {el()}",
                      flush=True)
            pd.DataFrame(rows).to_csv(RES / "gru_within.csv", index=False)

    if args.stage in ("all", "horizon"):
        # five seeds, as in the main experiment; existing cells are kept
        path = RES / "gru_horizon.csv"
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        done = {(r["horizon"], r["scenario"], r["seed"]) for r in rows}
        for H in HORIZONS:
            ds = D.assemble(args.data_root, horizon=H)
            for s, d in ds.items():
                for seed in range(5):
                    if (H, s, seed) in done:
                        continue
                    m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
                    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
                    mdl = fit_gru(tr, va, d["names"], seed)
                    r = evaluate(mdl.scores(te["X"], te["meta"]), te, sigma2[s])
                    r.update(model=NAME, scenario=s, seed=seed, horizon=H)
                    rows.append(r)
                print(f"  horizon H={H:2d} S{s} done {el()}", flush=True)
            pd.DataFrame(rows).to_csv(RES / "gru_horizon.csv", index=False)

    if args.stage in ("all", "cross"):
        rows = []
        for H in (1, H_MAIN):
            ds = D.assemble(args.data_root, horizon=H)
            pool = concat([ds[s] for s in (36, 37, 38)])
            key = pool["meta"]["seq"] + 1000 * pool["meta"]["scenario"]
            for seed in range(5):
                m_tr, m_va, _ = D.seq_split(key, seed=seed,
                                            fracs=(0.85, 0.15, 0.0))
                tr, va = subset(pool, m_tr), subset(pool, m_va)
                mdl = fit_gru(tr, va, ds[36]["names"], seed)
                r = evaluate(mdl.scores(ds[39]["X"], ds[39]["meta"]), ds[39],
                             sigma2[39])
                r.update(model=NAME, scenario="36-38->39", seed=seed, horizon=H)
                rows.append(r)
                print(f"  cross H={H} seed{seed} top1={r['top1']:.4f} {el()}",
                      flush=True)
            pd.DataFrame(rows).to_csv(RES / "gru_cross.csv", index=False)

    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
