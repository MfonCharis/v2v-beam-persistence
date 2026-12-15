"""Three checks that the GRU baseline is a fair, correctly trained model.

1. Reproduction: re-fit one stored (scenario, seed) cell in a fresh process and
   compare every metric with results/gru_within.csv.
2. Convergence: record train and validation loss per epoch, and report whether
   early stopping fired or the epoch cap was hit (a capped run may be undertrained).
3. Sensitivity: a small hyperparameter grid scored on the VALIDATION split only
   (test data is never used to choose settings). If the default is close to the
   best grid point, the comparison with persistence is not an artefact of
   untuned settings.

Writes results/gru_check.json.

    python check_gru.py --data-root <dir>
"""
from __future__ import annotations

import argparse
import itertools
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


class TracedGRU(M.GRUFactorised):
    """GRUFactorised that records per-epoch losses (training is unchanged)."""

    def _train_loop(self, net, Xtr, targets, Xva, targets_va, loss_fn, seed):
        torch = M._torch()
        self.history = []
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
        tgt_t = [torch.tensor(t, dtype=torch.long) for t in targets]
        Xva_t = torch.tensor(Xva, dtype=torch.float32)
        tgt_va = [torch.tensor(t, dtype=torch.long) for t in targets_va]
        n = len(Xtr_t)
        best, best_state, patience, stop = np.inf, None, 0, None
        g = torch.Generator().manual_seed(seed)
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(n, generator=g)
            tot = 0.0
            for s in range(0, n, self.bs):
                j = perm[s:s + self.bs]
                opt.zero_grad()
                loss = loss_fn(net(Xtr_t[j]), [t[j] for t in tgt_t])
                loss.backward()
                opt.step()
                tot += loss.item() * len(j)
            sched.step()
            net.eval()
            with torch.no_grad():
                vl = loss_fn(net(Xva_t), tgt_va).item()
            self.history.append((ep + 1, tot / n, vl))
            if vl < best - 1e-4:
                best, patience = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                patience += 1
                if patience >= 8:
                    stop = ep + 1
                    break
        self.stopped_early = stop
        self.best_val = best
        net.load_state_dict(best_state)
        net.eval()
        return net


def val_top1(mdl, va):
    return M.topk_acc(mdl.scores(va["X"], va["meta"]), va["y_b"], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()
    out = {}

    # ---- 1. reproduction -------------------------------------------------
    stored = pd.read_csv(RES / "gru_within.csv")
    s0, seed0 = int(stored.iloc[-1]["scenario"]), int(stored.iloc[-1]["seed"])
    ds = D.assemble(args.data_root, scenarios=(s0,), horizon=H_MAIN)
    d = ds[s0]
    sigma2 = PHY.noise_floor(d["meta"]["P_next"], d["meta"]["Pmin_next"])
    m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed0)
    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)
    mdl = M.GRUFactorised(d["names"], seed=seed0).fit(
        tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
        i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
    r = evaluate(mdl.scores(te["X"], te["meta"]), te, sigma2)
    row = stored.iloc[-1]
    keys = ["top1", "top3", "top5", "acc_array", "eta5_lo", "eta5_up"]
    delta = max(abs(r[k] - row[k]) for k in keys)
    out["reproduction"] = dict(scenario=s0, seed=seed0, max_abs_delta=delta,
                               top1_rerun=r["top1"], top1_stored=row["top1"])
    print(f"1) reproduce S{s0} seed{seed0}: max|delta| = {delta:.2e} "
          f"(top1 {r['top1']:.6f} vs stored {row['top1']:.6f})")

    # ---- 2 + 3. convergence and validation-only sensitivity --------------
    grid = list(itertools.product([64, 128, 256], [1e-3, 3e-3]))
    out["grid"] = []
    for s in (36, 38):                       # an easy and the hardest scenario
        dd = D.assemble(args.data_root, scenarios=(s,), horizon=H_MAIN)[s]
        m_tr, m_va, _ = D.seq_split(dd["meta"]["seq"], seed=0)
        tr, va = subset(dd, m_tr), subset(dd, m_va)
        for hidden, lr in grid:
            g = TracedGRU(dd["names"], seed=0, hidden=hidden)
            g.lr = lr
            g.fit(tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
                  i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
            rec = dict(scenario=s, hidden=hidden, lr=lr,
                       val_loss=g.best_val, val_top1=val_top1(g, va),
                       epochs_run=len(g.history),
                       early_stopped=g.stopped_early is not None,
                       final_train_loss=g.history[-1][1],
                       final_val_loss=g.history[-1][2])
            out["grid"].append(rec)
            print(f"   S{s} h={hidden:3d} lr={lr:.0e}: val_loss={g.best_val:.4f} "
                  f"val_top1={rec['val_top1']:.4f} epochs={rec['epochs_run']:2d} "
                  f"early_stop={rec['early_stopped']}", flush=True)

    (RES / "gru_check.json").write_text(json.dumps(out, indent=2))
    gdf = pd.DataFrame(out["grid"])
    for s, sub in gdf.groupby("scenario"):
        dflt = sub[(sub.hidden == 128) & (sub.lr == 1e-3)].iloc[0]
        best = sub.loc[sub.val_loss.idxmin()]
        print(f"S{s}: default val_top1={dflt.val_top1:.4f}; best-by-val-loss "
              f"(h={best.hidden}, lr={best.lr:.0e}) val_top1={best.val_top1:.4f}; "
              f"grid range {sub.val_top1.min():.4f}-{sub.val_top1.max():.4f}")
    print("wrote results/gru_check.json")


if __name__ == "__main__":
    main()
