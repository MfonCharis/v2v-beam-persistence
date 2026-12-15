"""End-to-end experiment driver.

Produces every number, table, and figure used in the manuscript from the real
DeepSense 6G V2V scenario CSVs (36-39).  Nothing is hard-coded: if the data
changes, the outputs change with it.

    python run_all.py --data-root <dir containing scenario36..39.csv>

Experiments
-----------
horizon   prediction lead H in {1,2,5,10,20,30} samples at 10 Hz, all models
main      operating point H=10 (1.0 s), all models, 5 seeds, all scenarios
cross     train on S36-S38, test on the held-out S39
leakage   sequence-disjoint vs random splitting, to quantify the inflation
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

RES = pathlib.Path(__file__).parent / "results"
KS = (1, 2, 3, 5, 8, 10)
HORIZONS = (1, 2, 5, 10, 20, 30)
H_MAIN = 10               # 1.0 s at the dataset's 10 Hz logging rate

FAST_MODELS = ("Persistence", "Markov offset", "AoA LUT",
               "Random forest (residual)", "MTL factorised (ours)")


# --------------------------------------------------------------------------
def fit_all(tr, va, seed, only=None):
    """Train models on one split. Returns name -> fitted predictor."""
    want = (lambda n: only is None or n in only)
    out = {}

    if want("Persistence"):
        out["Persistence"] = M.Persistence().fit(tr["X"], tr["y_b"], tr["meta"])
    if want("Markov offset"):
        out["Markov offset"] = M.MarkovOffset().fit(tr["X"], tr["y_b"],
                                                    tr["meta"])
    if want("AoA LUT"):
        lut = M.AoALUT()
        lut.fit(tr["X"], tr["y_b"], tr["meta"],
                bearing_tr=tr["meta"]["bearing_t"])
        out["AoA LUT"] = lut
    if want("kNN"):
        out["kNN"] = M.make_knn(seed).fit(tr["X"], tr["y_b"], tr["meta"])
    if want("Random forest (flat)"):
        out["Random forest (flat)"] = M.make_rf(seed).fit(
            tr["X"], tr["y_b"], tr["meta"])
    if want("Random forest (residual)"):
        out["Random forest (residual)"] = M.make_rf_residual(seed).fit(
            tr["X"], tr["y_b"], tr["meta"], y_a=tr["y_a"], y_i=tr["y_i"])
    if want("MLP single task"):
        out["MLP single task"] = M.MLPSingle(seed=seed).fit(
            tr["X"], tr["y_b"], tr["meta"], Xva=va["X"], yva=va["y_b"])
    if want("MTL factorised (ours)"):
        out["MTL factorised (ours)"] = M.MTLFactorised(seed=seed).fit(
            tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
            i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
    return out


def score_of(model, name, split):
    if name == "AoA LUT":
        return model.scores(split["X"], split["meta"],
                            bearing=split["meta"]["bearing_t"])
    return model.scores(split["X"], split["meta"])


def subset(d, m):
    return dict(X=d["X"][m], y_b=d["y_b"][m], y_a=d["y_a"][m], y_i=d["y_i"][m],
                meta={k: v[m] for k, v in d["meta"].items()})


def concat(ds):
    meta = {k: np.concatenate([d["meta"][k] for d in ds]) for k in ds[0]["meta"]}
    return dict(X=np.vstack([d["X"] for d in ds]),
                y_b=np.concatenate([d["y_b"] for d in ds]),
                y_a=np.concatenate([d["y_a"] for d in ds]),
                y_i=np.concatenate([d["y_i"] for d in ds]), meta=meta)


def evaluate(scores, split, sigma2):
    y_b, y_a = split["y_b"], split["y_a"]
    P_next, Pmin_next = split["meta"]["P_next"], split["meta"]["Pmin_next"]

    row = {f"top{k}": M.topk_acc(scores, y_b, k) for k in KS}
    pred_b = scores.argmax(1)
    pred_a = (pred_b // D.B_A).astype(int)
    row["acc_array"] = float(np.mean(pred_a == y_a))
    row["acc_inarray"] = float(np.mean((pred_b % D.B_A) == (y_b % D.B_A)))
    row["ece"] = M.ece(scores, y_b)

    for k in (1, 5):
        tb = M.topk_beams(scores, k)
        lo, up = PHY.rate_retention_bounds(tb, y_b, P_next, Pmin_next, sigma2,
                                             split["meta"]["BB_next"])
        row[f"eta{k}_lo"], row[f"eta{k}_up"] = lo, up
        o_up, o_lo = PHY.outage_rate(tb, y_b, P_next, Pmin_next, sigma2, 10.0,
                                     split["meta"]["BB_next"])
        row[f"outage{k}_lo"], row[f"outage{k}_up"] = o_up, o_lo

    pen = PHY.face_penalty_db(pred_a, y_a, P_next)
    row["face_pen_mean_db"] = float(np.mean(pen))
    bad = pen < -0.01
    row["face_pen_when_wrong_db"] = float(np.mean(pen[bad])) if bad.any() else 0.0
    row["n_test"] = int(len(y_b))
    return row


def save_correct(scores, y_b, path):
    np.save(path, (scores.argmax(1) == y_b))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--stage", default="all",
                    choices=["all", "horizon", "main", "cross", "leakage"])
    args = ap.parse_args()

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "correct").mkdir(exist_ok=True)
    seeds = list(range(args.seeds))
    t0 = time.time()

    def elapsed():
        return f"{time.time() - t0:7.0f}s"

    # noise floor is horizon-independent; compute once from H=1 windows
    ds1 = D.assemble(args.data_root, horizon=1)
    sigma2 = {s: PHY.noise_floor(d["meta"]["P_next"], d["meta"]["Pmin_next"])
              for s, d in ds1.items()}
    json.dump({str(k): v for k, v in sigma2.items()},
              open(RES / "noise_floor.json", "w"), indent=2)
    print("noise floor per scenario:",
          {k: f"{v:.3e}" for k, v in sigma2.items()})
    for s, d in ds1.items():
        print(f"  S{s}: {d['X'].shape[0]} windows, {d['X'].shape[1]} features")
    del ds1

    # ---------------- horizon sweep ---------------------------------------
    if args.stage in ("all", "horizon"):
        # Same number of seeds as the main experiment. Cells already computed are
        # kept, so extending an earlier run adds only the missing seeds.
        path = RES / "horizon.csv"
        rows = pd.read_csv(path).to_dict("records") if path.exists() else []
        done = {(r["horizon"], r["scenario"], r["seed"]) for r in rows}
        for H in HORIZONS:
            ds = D.assemble(args.data_root, horizon=H)
            for s, d in ds.items():
                for seed in seeds:
                    if (H, s, seed) in done:
                        continue
                    m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
                    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
                    for name, mdl in fit_all(tr, va, seed,
                                             only=FAST_MODELS).items():
                        r = evaluate(score_of(mdl, name, te), te, sigma2[s])
                        r.update(model=name, scenario=s, seed=seed, horizon=H)
                        rows.append(r)
                print(f"  horizon H={H:2d} S{s} done {elapsed()}")
            pd.DataFrame(rows).to_csv(RES / "horizon.csv", index=False)
        print("horizon sweep written")

    # ---------------- main operating point --------------------------------
    if args.stage in ("all", "main"):
        rows = []
        ds = D.assemble(args.data_root, horizon=H_MAIN)
        for s, d in ds.items():
            for seed in seeds:
                m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
                tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
                for name, mdl in fit_all(tr, va, seed).items():
                    sc = score_of(mdl, name, te)
                    r = evaluate(sc, te, sigma2[s])
                    r.update(model=name, scenario=s, seed=seed, horizon=H_MAIN)
                    rows.append(r)
                    if seed == 0:
                        tag = name.replace(" ", "_").replace("(", "").replace(")", "")
                        save_correct(sc, te["y_b"],
                                     RES / "correct" / f"S{s}_{tag}.npy")
                print(f"  main S{s} seed{seed} done {elapsed()}")
            pd.DataFrame(rows).to_csv(RES / "within.csv", index=False)
        print("main results written")

    # ---------------- cross-scenario --------------------------------------
    if args.stage in ("all", "cross"):
        rows = []
        for H in (1, H_MAIN):
            ds = D.assemble(args.data_root, horizon=H)
            pool = concat([ds[s] for s in (36, 37, 38)])
            key = pool["meta"]["seq"] + 1000 * pool["meta"]["scenario"]
            for seed in seeds:
                m_tr, m_va, _ = D.seq_split(key, seed=seed,
                                            fracs=(0.85, 0.15, 0.0))
                tr, va = subset(pool, m_tr), subset(pool, m_va)
                for name, mdl in fit_all(tr, va, seed, only=FAST_MODELS).items():
                    r = evaluate(score_of(mdl, name, ds[39]), ds[39], sigma2[39])
                    r.update(model=name, scenario="36-38->39", seed=seed,
                             horizon=H)
                    rows.append(r)
                print(f"  cross H={H} seed{seed} done {elapsed()}")
            pd.DataFrame(rows).to_csv(RES / "cross.csv", index=False)
        print("cross-scenario results written")

    # ---------------- split protocol --------------------------------------
    if args.stage in ("all", "leakage"):
        rows = []
        ds = D.assemble(args.data_root, horizon=H_MAIN)
        for s, d in ds.items():
            for seed in seeds[:3]:
                for proto in ("sequence", "random"):
                    if proto == "sequence":
                        m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
                    else:
                        m_tr, m_va, m_te = D.random_split(len(d["y_b"]), seed=seed)
                    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
                    mdl = M.make_rf_residual(seed).fit(
                        tr["X"], tr["y_b"], tr["meta"], y_a=tr["y_a"],
                        y_i=tr["y_i"])
                    sc = mdl.scores(te["X"], te["meta"])
                    rows.append(dict(scenario=s, seed=seed, protocol=proto,
                                     top1=M.topk_acc(sc, te["y_b"], 1),
                                     top5=M.topk_acc(sc, te["y_b"], 5)))
            print(f"  leakage S{s} done {elapsed()}")
        pd.DataFrame(rows).to_csv(RES / "leakage.csv", index=False)
        print("leakage results written")

    print(f"\nfinished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
