"""Choose the GRU's hyperparameters on validation data only.

Grid: hidden size {64, 128, 256} x learning rate {1e-3, 3e-3}, at the 1.0 s
horizon, on the seed-0 training/validation split of every scenario. The chosen
setting is the one with the lowest validation loss averaged over the four
scenarios. Test data is never used. The choice is written to
results/gru_config.json and read by run_gru.py.

Only the GRU is tuned. Tuning can only make it stronger, so any conclusion that
it does not beat persistence is conservative.

    python select_gru.py --data-root <dir>
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
from run_all import subset, H_MAIN   # noqa: E402
from check_gru import TracedGRU, val_top1   # noqa: E402

RES = pathlib.Path(__file__).parent / "results"
GRID = list(itertools.product([64, 128, 256], [1e-3, 3e-3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()

    # reuse grid points already computed by check_gru.py
    done = json.loads((RES / "gru_check.json").read_text())["grid"]
    rows = list(done)
    have = {(r["scenario"], r["hidden"], r["lr"]) for r in rows}

    for s in D.SCENARIOS:
        if all((s, h, lr) in have for h, lr in GRID):
            continue
        d = D.assemble(args.data_root, scenarios=(s,), horizon=H_MAIN)[s]
        m_tr, m_va, _ = D.seq_split(d["meta"]["seq"], seed=0)
        tr, va = subset(d, m_tr), subset(d, m_va)
        for h, lr in GRID:
            if (s, h, lr) in have:
                continue
            g = TracedGRU(d["names"], seed=0, hidden=h)
            g.lr = lr
            g.fit(tr["X"], tr["y_a"], tr["y_i"], va["X"], va["y_a"], va["y_i"],
                  i_prev=tr["meta"]["i_prev"], i_prev_va=va["meta"]["i_prev"])
            rows.append(dict(scenario=s, hidden=h, lr=lr, val_loss=g.best_val,
                             val_top1=val_top1(g, va), epochs_run=len(g.history),
                             early_stopped=g.stopped_early is not None))
            print(f"   S{s} h={h:3d} lr={lr:.0e}: val_loss={g.best_val:.4f} "
                  f"val_top1={rows[-1]['val_top1']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / "gru_grid.csv", index=False)
    tab = df.groupby(["hidden", "lr"]).agg(mean_val_loss=("val_loss", "mean"),
                                          mean_val_top1=("val_top1", "mean"))
    # a second, scale-free criterion: mean rank of validation loss per scenario
    df["rank"] = df.groupby("scenario")["val_loss"].rank()
    tab["mean_rank"] = df.groupby(["hidden", "lr"])["rank"].mean()
    print(tab.sort_values("mean_val_loss").to_string())

    h, lr = tab["mean_val_loss"].idxmin()
    agree = tab["mean_rank"].idxmin() == (h, lr)
    cfg = dict(hidden=int(h), lr=float(lr), criterion="mean validation loss "
               "over the four scenarios, seed-0 split, 1.0 s horizon",
               rank_criterion_agrees=bool(agree),
               default=dict(hidden=128, lr=1e-3))
    (RES / "gru_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"\nselected hidden={h}, lr={lr:.0e} "
          f"(mean-rank criterion {'agrees' if agree else 'DISAGREES'})")


if __name__ == "__main__":
    main()
