"""Recheck the GRU results: paired margins, tuning effect, and reproduction.

Every comparison is paired on identical (scenario, seed[, horizon]) cells, so a
difference reflects the models, not the test split.

    python recheck_gru.py --data-root <dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
import models as M        # noqa: E402
import phy as PHY         # noqa: E402
from run_all import subset, evaluate, H_MAIN  # noqa: E402

RES = pathlib.Path(__file__).parent / "results"
G, P, RF = "GRU factorised", "Persistence", "Random forest (residual)"


def ci95(x):
    """95% CI half-width with the Student t value (few seeds)."""
    from scipy import stats
    x = np.asarray(x, float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def paired(df, a, b, keys):
    """Mean and CI over seeds of (a - b), pooling scenarios with equal weight."""
    piv = df.pivot_table(index=keys, columns="model", values="top1")
    d = (piv[a] - piv[b]).groupby([k for k in keys if k != "scenario"]).mean()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()
    report = {}

    # ---- 1. paired margins at every horizon ------------------------------
    hz = pd.concat([pd.read_csv(RES / "horizon.csv"),
                    pd.read_csv(RES / "gru_horizon.csv")])
    print("1) paired top-1 margin (pp), mean +- 95% CI over seeds")
    print(f"   {'H (s)':>6} {'GRU-Pers':>16} {'RF-Pers':>16} {'GRU-RF':>16}")
    rows = []
    for h, sub in hz.groupby("horizon"):
        r = {}
        for name, a, b in (("GRU-Pers", G, P), ("RF-Pers", RF, P), ("GRU-RF", G, RF)):
            d = paired(sub, a, b, ["scenario", "seed"])
            r[name] = (100 * d.mean(), 100 * ci95(d))
        rows.append(dict(horizon=h, **{k: v[0] for k, v in r.items()},
                         **{k + "_ci": v[1] for k, v in r.items()}))
        print(f"   {h*0.1:6.1f} " + " ".join(
            f"{r[k][0]:+7.2f} +- {r[k][1]:5.2f}" for k in r))
    report["horizon"] = rows

    # ---- 2. effect of tuning at 1.0 s (same cells) -----------------------
    tuned = pd.read_csv(RES / "gru_within.csv").set_index(["scenario", "seed"])
    default = (pd.read_csv(RES / "gru_within_default_h128_lr1e-3.csv")
               .set_index(["scenario", "seed"]))
    common = tuned.index.intersection(default.index)
    diff = (tuned.loc[common, "top1"] - default.loc[common, "top1"])
    per_seed = diff.groupby("seed").mean()
    print(f"\n2) tuned minus default GRU at 1.0 s, {len(common)} common cells: "
          f"{100*per_seed.mean():+.2f} +- {100*ci95(per_seed):.2f} pp")
    report["tuning_effect_pp"] = (100 * per_seed.mean(), 100 * ci95(per_seed),
                                  int(len(common)))

    # ---- 3. reproduce one tuned cell -------------------------------------
    cfg = json.loads((RES / "gru_config.json").read_text())
    s0, seed0 = 37, 3
    d = D.assemble(args.data_root, scenarios=(s0,), horizon=H_MAIN)[s0]
    sigma2 = PHY.noise_floor(d["meta"]["P_next"], d["meta"]["Pmin_next"])
    m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed0)
    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
    mdl = M.GRUFactorised(d["names"], seed=seed0, hidden=cfg["hidden"],
                          lr=cfg["lr"]).fit(
        tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
        i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
    r = evaluate(mdl.scores(te["X"], te["meta"]), te, sigma2)
    stored = tuned.loc[(s0, seed0)]
    delta = max(abs(r[k] - stored[k]) for k in ("top1", "top3", "top5", "acc_array"))
    print(f"\n3) reproduce tuned S{s0} seed{seed0}: max|delta| = {delta:.2e} "
          f"(top1 {r['top1']:.6f} vs stored {stored['top1']:.6f})")
    report["reproduction_max_delta"] = delta

    (RES / "gru_recheck.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
