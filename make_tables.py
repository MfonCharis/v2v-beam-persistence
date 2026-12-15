"""Turn the raw result CSVs into the LaTeX tables, figures, and macros the paper uses.

Rules this file follows, so every claim in the paper can be traced and defended:

* Models are chosen by their role in ``src/registry.py``, never by name.
* The "strongest learned model" is chosen by the single rule in
  ``registry.strongest_learned`` (highest pooled top-1 at 1.0 s). Choosing on test
  data can only overstate the benefit of learning, so comparisons against
  persistence that use it are conservative for the paper's conclusion.
* Captions describe what a table shows. Claims about results are made in the
  text, through the macros written to ``numbers.tex``.

Run after run_all.py (and run_extra.py / run_gru.py), then copy results/*.tex and
results/*.pdf for the manuscript build.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import registry as R  # noqa: E402

RES = pathlib.Path(__file__).parent / "results"
plt.rcParams.update({"font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 150})

H_MAIN = 10   # main operating point, samples (1.0 s at 10 Hz)
DT = 0.1      # seconds per sample
REF = R.reference()
GEO = R.geometric()
HWORD = {1: "One", 2: "Two", 5: "Five", 10: "Ten", 20: "Twenty", 30: "Thirty"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def load(stem):
    """Base results plus any separately run baseline (gru_<stem>.csv).

    Models are compared only on the cells (scenario, seed, horizon) that every
    model shares. A model whose results do not cover all of the reference's
    cells is dropped with a warning, so a partly finished run can never be
    averaged over an easier subset of scenarios and compared with the rest.
    """
    df = pd.read_csv(RES / f"{stem}.csv")
    extra = RES / f"gru_{stem}.csv"
    if extra.exists():
        df = pd.concat([df, pd.read_csv(extra)], ignore_index=True)
    keys = [k for k in ("scenario", "seed", "horizon") if k in df.columns]
    cells = lambda sub: set(map(tuple, sub[keys].astype(str).values))  # noqa: E731
    need = cells(df[df.model == REF])
    for n in df.model.unique():
        have = cells(df[df.model == n])
        if not need <= have:
            print(f"!! {stem}: '{n}' covers {len(have & need)}/{len(need)} "
                  f"cells; excluded until complete")
            df = df[df.model != n]
    return df


def ci95(x):
    """Half-width of a 95% confidence interval for the mean.

    Uses the Student t critical value with n-1 degrees of freedom. With the 3 to
    5 seeds used here, the normal value 1.96 would understate the interval by a
    factor of 1.4 (n=5) to 2.2 (n=3).
    """
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return 0.0
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def agg(df, keys, cols):
    g = df.groupby(keys)
    return g[cols].mean(), g[cols].agg(ci95)


def fmt(m, c, scale=100, nd=1):
    return f"{scale*m:.{nd}f}\\,$\\pm$\\,{scale*c:.{nd}f}"


def nseeds_word(stem):
    """Number of seeds in a results file, as a word, for captions."""
    w = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    n = int(pd.read_csv(RES / f"{stem}.csv")["seed"].nunique())
    return w.get(n, str(n))


def present(names, available):
    return [n for n in names if n in set(available)]


def pooled(df, cols):
    """Mean over seeds of the per-seed mean over scenarios (equal scenario weight)."""
    per = df.groupby(["model", "seed"])[cols].mean().reset_index()
    return agg(per, "model", cols)


def selected_model():
    """Apply the paper's selection rule to the 1.0 s results."""
    m, _ = pooled(load("within"), ["top1"])
    return R.strongest_learned(m["top1"].to_dict())


def write(name, lines):
    (RES / name).write_text("\n".join(lines))


def table(label, caption, colspec, header, rows, star=False, pre=()):
    env = "table*" if star else "table"
    return ([rf"\begin{{{env}}}[!t]", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\centering",
             r"\renewcommand{\arraystretch}{1.15}", *pre,
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header,
             r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
             rf"\end{{{env}}}"])


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def table_main():
    cols = ["top1", "top3", "top5", "acc_array", "eta5_lo", "eta5_up", "ece"]
    m, c = pooled(load("within"), cols)
    best1 = m["top1"].max()
    rows = []
    for n in present(R.ORDER, m.index):
        r, e = m.loc[n], c.loc[n]
        lbl, t1 = R.label(n), fmt(r["top1"], e["top1"])
        if r["top1"] >= best1 - 1e-12:
            lbl, t1 = rf"\textbf{{{lbl}}}", rf"\textbf{{{t1}}}"
        rows.append(f"{lbl} & {t1} & {fmt(r['top3'], e['top3'])} & "
                    f"{fmt(r['top5'], e['top5'])} & "
                    f"{fmt(r['acc_array'], e['acc_array'])} & "
                    f"[{100*r['eta5_lo']:.1f}, {100*r['eta5_up']:.1f}] & "
                    f"{r['ece']:.3f} \\\\")
    write("table_main.tex", table(
        "tab:main",
        r"Next-beam prediction at a $1.0$\,s horizon ($H=10$ samples at 10\,Hz) "
        r"on DeepSense~6G V2V scenarios 36--39, split by sequence, "
        r"mean\,$\pm$\,95\% CI over five seeds and four scenarios. $\eta_5$ is "
        r"given as bounds because the index files report only the strongest and "
        r"weakest beam power on each face (Sec.~\ref{sec:phy}). Bold marks the "
        r"highest top-1.",
        "@{}lcccccc@{}",
        [r"Model & Top~1 (\%) & Top~3 (\%) & Top~5 (\%) & Face (\%) & "
         r"$\eta_5$ (\%) & ECE \\"], rows, star=True))


def table_horizon():
    per = load("horizon").groupby(["model", "horizon", "seed"])["top1"].mean()
    m = per.groupby(["model", "horizon"]).mean()
    hs = sorted(m.index.get_level_values(1).unique())
    rows = []
    for n in present(R.ORDER, m.index.get_level_values(0)):
        cells = [f"{100*m.loc[(n, h)]:.1f}" if (n, h) in m.index else "n/a"
                 for h in hs]
        rows.append(f"{R.label(n)} & " + " & ".join(cells) + r" \\")
    write("table_horizon.tex", table(
        "tab:horizon",
        rf"Top-1 beam accuracy (\%) against prediction horizon, mean over four "
        rf"scenarios and {nseeds_word('horizon')} seeds.",
        "@{}l" + "c" * len(hs) + "@{}",
        ["Model & " + " & ".join(f"${h*DT:.1f}$\\,s" for h in hs) + r" \\"],
        rows, pre=[r"\setlength{\tabcolsep}{4pt}"]))


def table_phy():
    cols = ["eta1_lo", "eta1_up", "eta5_lo", "eta5_up", "face_pen_when_wrong_db"]
    m, _ = pooled(load("within"), cols)
    rows = [f"{R.label(n)} & {100*m.loc[n,'eta1_lo']:.1f}--{100*m.loc[n,'eta1_up']:.1f}"
            f" & {100*m.loc[n,'eta5_lo']:.1f}--{100*m.loc[n,'eta5_up']:.1f}"
            f" & {m.loc[n,'face_pen_when_wrong_db']:.1f} \\\\"
            for n in present(R.ORDER, m.index)]
    write("table_phy.tex", table(
        "tab:phy",
        r"Physical-layer results at the $1.0$\,s horizon. Rate retention is given "
        r"as the exact bounds implied by the per-face power bounds. The face "
        r"penalty is the measured power lost on samples where the model selects "
        r"the wrong array face (Eq.~\eqref{eq:facepen}); it is exact because both "
        r"terms are reported maxima.",
        "@{}lccc@{}",
        [r"Model & $\eta_1$ (\%) & $\eta_5$ (\%) & Face pen.\ (dB) \\"], rows,
        pre=[r"\setlength{\tabcolsep}{4pt}", r"\small"]))


def table_cross():
    wm, _ = pooled(load("within"), ["top1", "top5"])
    cx = load("cross")
    cm, _ = pooled(cx[cx["horizon"] == H_MAIN], ["top1", "top5"])
    rows = [f"{R.label(n)} & {100*wm.loc[n,'top1']:.1f} & {100*wm.loc[n,'top5']:.1f}"
            f" & {100*cm.loc[n,'top1']:.1f} & {100*cm.loc[n,'top5']:.1f} \\\\"
            for n in present(R.ORDER, cm.index) if n in wm.index]
    write("table_cross.tex", table(
        "tab:cross",
        r"Within-scenario versus held-out-scenario performance at the $1.0$\,s "
        r"horizon. For the held-out columns, models are trained on S36--S38 and "
        r"tested on S39, which is not used in training.",
        "@{}lcccc@{}",
        [r"& \multicolumn{2}{c}{Within scenario} & "
         r"\multicolumn{2}{c}{S36--38 $\rightarrow$ S39} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Model & Top~1 & Top~5 & Top~1 & Top~5 \\"], rows,
        pre=[r"\setlength{\tabcolsep}{4pt}"]))


def table_leakage():
    df = pd.read_csv(RES / "leakage.csv")
    m, c = agg(df.groupby(["protocol", "seed"])[["top1", "top5"]].mean()
               .reset_index(), "protocol", ["top1", "top5"])
    rows = [f"{p.capitalize()}-disjoint & {fmt(m.loc[p,'top1'], c.loc[p,'top1'])}"
            f" & {fmt(m.loc[p,'top5'], c.loc[p,'top5'])} \\\\"
            for p in ("sequence", "random") if p in m.index]
    rows += [r"\midrule",
             f"Inflation & +{100*(m.loc['random','top1']-m.loc['sequence','top1']):.1f}"
             f" & +{100*(m.loc['random','top5']-m.loc['sequence','top5']):.1f} \\\\"]
    write("table_leakage.tex", table(
        "tab:leakage",
        rf"Effect of the splitting method at the $1.0$\,s horizon "
        rf"({R.prose(R.ANALYSIS_MODEL)}, mean\,$\pm$\,95\% CI over "
        rf"{nseeds_word('leakage')} seeds and four scenarios).",
        "@{}lcc@{}", [r"Split & Top~1 (\%) & Top~5 (\%) \\"], rows))


def table_scenarios():
    rows_in = json.load(open(RES / "audit.json"))

    def thou(n):
        return f"{n:,}".replace(",", "{,}")

    rows = [f"S{r['scenario']} & {thou(r['rows'])} & {r['n_sequences']} & "
            f"{r['range_m_median']:.1f} & {r['face_margin_db_median']:.1f} & "
            f"{100*r['label_algebra_match']:.1f}\\% \\\\" for r in rows_in]
    total = sum(r["rows"] for r in rows_in)
    held = sum(r["label_algebra_match"] * r["rows"] for r in rows_in) / total
    rows += [r"\midrule",
             f"Total & {thou(total)} & {sum(r['n_sequences'] for r in rows_in)} "
             f"& n/a & n/a & {100*held:.1f}\\% \\\\"]
    write("table_scenarios.tex", table(
        "tab:scenarios",
        r"DeepSense~6G V2V scenarios as measured from the released index files by "
        r"the audit script. The last column is the fraction of samples on which the "
        r"published overall beam index equals the composition of the strongest "
        r"face and its best in-array index, Eq.~\eqref{eq:verified}.",
        "@{}lccccc@{}",
        [r"Scen. & Samples & Seq. & Range & Margin & Eq.~\eqref{eq:verified} \\",
         r" & & & (m) & (dB) & holds \\"], rows,
        pre=[r"\setlength{\tabcolsep}{4pt}"]))


GROUP_LABEL = {"geometry": "Geometry (GPS)", "history": "Beam history",
               "power": "Per-face power"}


GROUP_SHORT = {"geometry": "geometry", "history": "history", "power": "power"}


def group_label(g):
    parts = g.split("+")
    if len(parts) == len(GROUP_LABEL):
        return "All features"
    if len(parts) == 1:
        return GROUP_LABEL[g]
    return " + ".join(GROUP_SHORT[p] for p in parts).capitalize()


def table_ablation():
    df = pd.read_csv(RES / "ablation.csv")
    m, c = agg(df.groupby(["groups", "seed"])[["top1", "top5", "acc_array"]]
               .mean().reset_index(), "groups", ["top1", "top5", "acc_array"])
    nf = df.groupby("groups")["n_features"].first()
    order = sorted(m.index, key=lambda g: (g.count("+"), list(GROUP_LABEL).index(
        g.split("+")[0])))
    best1 = m["top1"].max()
    rows = []
    for g in order:
        t1 = fmt(m.loc[g, "top1"], c.loc[g, "top1"])
        if m.loc[g, "top1"] >= best1 - 1e-12:
            t1 = rf"\textbf{{{t1}}}"
        rows.append(f"{group_label(g)} & {int(nf[g])} & {t1} & "
                    f"{fmt(m.loc[g,'top5'], c.loc[g,'top5'])} & "
                    f"{fmt(m.loc[g,'acc_array'], c.loc[g,'acc_array'])} \\\\")
    write("table_ablation.tex", table(
        "tab:ablation",
        rf"Feature-group ablation of the {R.prose(R.ANALYSIS_MODEL)} at the "
        rf"$1.0$\,s horizon, mean\,$\pm$\,95\% CI over five seeds and four "
        rf"scenarios. Bold marks the highest top-1.",
        "@{}lcccc@{}",
        [r"Feature group & \# feat. & Top~1 (\%) & Top~5 (\%) & Face (\%) \\"],
        rows, pre=[r"\setlength{\tabcolsep}{4pt}"]))


def table_mcnemar():
    df = pd.read_csv(RES / "mcnemar.csv").sort_values("scenario")
    rows = [f"S{int(r.scenario)} & {100*r.pers_acc:.1f} & {100*r.model_acc:.1f} & "
            f"{int(r.model_only)} & {int(r.pers_only)} & "
            f"{'$<$0.001' if r.p_value < 1e-3 else f'{r.p_value:.3f}'} \\\\"
            for r in df.itertuples()]
    write("table_mcnemar.tex", table(
        "tab:mcnemar",
        rf"Paired McNemar test of the {R.prose(R.ANALYSIS_MODEL)} against "
        rf"persistence at the $1.0$\,s horizon, per scenario, on the test split of "
        rf"seed 0. $n_{{10}}$ counts samples where only the model is correct, "
        rf"$n_{{01}}$ samples where only persistence is.",
        "@{}lccccc@{}",
        [r"Scen. & Pers.\ (\%) & Model (\%) & $n_{10}$ & $n_{01}$ & $p$ \\"],
        rows, pre=[r"\setlength{\tabcolsep}{4pt}"]))


def table_per_scenario():
    df = load("within")
    m = (df.groupby(["model", "scenario", "seed"])[["top1", "top5", "acc_array"]]
         .mean().groupby(["model", "scenario"]).mean())
    scen = sorted(df["scenario"].unique())
    rows = []
    for n in R.headline(m.index.get_level_values(0)):
        cells = []
        for s in scen:
            r = m.loc[(n, s)]
            cells += [f"{100*r['top1']:.1f}", f"{100*r['top5']:.1f}",
                      f"{100*r['acc_array']:.1f}"]
        rows.append(f"{R.label(n)} & " + " & ".join(cells) + r" \\")
    write("table_perscenario.tex", table(
        "tab:perscenario",
        r"Per-scenario next-beam accuracy at the $1.0$\,s horizon, mean over five "
        r"seeds: top-1 (T1), top-5 (T5), and array-face accuracy (Face).",
        "@{}l" + "ccc" * len(scen) + "@{}",
        [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{S{s}}}" for s in scen)
         + r" \\",
         " ".join(rf"\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(scen))),
         "Model & " + " & ".join("T1 & T5 & Face" for _ in scen) + r" \\"],
        rows, star=True, pre=[r"\setlength{\tabcolsep}{5pt}"]))


def table_outage():
    cols = ["outage1_lo", "outage1_up", "outage5_lo", "outage5_up"]
    m, _ = pooled(load("within"), cols)
    rows = [f"{R.label(n)} & {100*m.loc[n,'outage1_lo']:.1f}--"
            f"{100*m.loc[n,'outage1_up']:.1f} & {100*m.loc[n,'outage5_lo']:.1f}--"
            f"{100*m.loc[n,'outage5_up']:.1f} \\\\" for n in R.headline(m.index)]
    write("table_outage.tex", table(
        "tab:outage",
        r"Fraction of samples in outage, below a $10$\,dB (referenced) SNR "
        r"threshold, at the $1.0$\,s horizon, given as bounds as in "
        r"Sec.~\ref{sec:phy}.",
        "@{}lcc@{}",
        [r"Model & Outage @ $K{=}1$ (\%) & Outage @ $K{=}5$ (\%) \\"], rows,
        pre=[r"\setlength{\tabcolsep}{5pt}"]))


def table_complexity():
    c = json.loads((RES / "complexity.json").read_text())
    by = {r["model"]: r for r in c["rows"]}
    unit = {"rule": "n/a", "table": "table", "nodes": "tree nodes",
            "weights": "weights"}
    rows = []
    for n in present(R.ORDER, by):
        r = by[n]
        size = "0" if r["params"] == 0 else f"{r['params']:,}".replace(",", "{,}")
        rows.append(f"{R.label(n)} & {size} & {unit[r['kind']]} & "
                    f"{1000*r['latency_ms']:.1f} \\\\")
    write("table_complexity.tex", table(
        "tab:complexity",
        rf"Measured model size and inference cost on one CPU thread, "
        rf"{c['n_test']} test samples of {c['n_features']} features. Size is given "
        rf"in the natural unit of each model family (learnable weights, tree "
        rf"nodes, or table entries); latency is the median per-sample cost of the "
        rf"scoring call.",
        "@{}lrll@{}", [r"Model & Size & Unit & Latency ($\mu$s) \\"], rows,
        pre=[r"\setlength{\tabcolsep}{5pt}"]))


def table_perhorizon():
    """Top-1 per scenario and horizon, for the reference and residual models."""
    hz = load("horizon")
    m = (hz.groupby(["model", "scenario", "horizon", "seed"])["top1"].mean()
         .groupby(["model", "scenario", "horizon"]).mean())
    models = [REF] + R.residual(m.index.get_level_values(0))
    scen = sorted(hz["scenario"].unique())
    hs = sorted(hz["horizon"].unique())
    rows = []
    for i, s in enumerate(scen):
        if i:
            rows.append(r"\midrule")
        for j, n in enumerate(models):
            lead = rf"\multirow{{{len(models)}}}{{*}}{{S{int(s)}}}" if j == 0 else ""
            rows.append(f"{lead} & {R.label(n)} & " + " & ".join(
                f"{100*m.loc[(n, s, h)]:.1f}" for h in hs) + r" \\")
    write("table_perhorizon.tex", table(
        "tab:perhorizon",
        rf"Top-1 accuracy (\%) per scenario against prediction horizon, mean over "
        rf"{nseeds_word('horizon')} seeds.",
        "@{}ll" + "c" * len(hs) + "@{}",
        ["Scen. & Model & " + " & ".join(f"${h*DT:.1f}$\\,s" for h in hs) + r" \\"],
        rows, pre=[r"\setlength{\tabcolsep}{3pt}", r"\footnotesize"]))


def table_grugrid():
    df = pd.read_csv(RES / "gru_grid.csv")
    cfg = json.loads((RES / "gru_config.json").read_text())
    df["rank"] = df.groupby("scenario")["val_loss"].rank()
    piv = df.pivot_table(index=["hidden", "lr"], columns="scenario",
                         values="val_loss")
    agg_ = df.groupby(["hidden", "lr"]).agg(loss=("val_loss", "mean"),
                                            top1=("val_top1", "mean"),
                                            rank=("rank", "mean"))
    scen = list(piv.columns)

    def lr_tex(x):
        e = int(np.floor(np.log10(x)))
        m = x / 10 ** e
        return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:g}{{\\times}}10^{{{e}}}$"

    rows = []
    for (h, lr), r in piv.iterrows():
        a = agg_.loc[(h, lr)]
        cells = [f"{r[s]:.3f}" for s in scen] + [f"{a.loss:.3f}",
                                                 f"{100*a.top1:.1f}", f"{a['rank']:.2f}"]
        sel = (h == cfg["hidden"] and abs(lr - cfg["lr"]) < 1e-12)
        if sel:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        rows.append(f"{int(h)} & {lr_tex(lr)} & " + " & ".join(cells) + r" \\")
    write("table_grugrid.tex", table(
        "tab:grugrid",
        r"GRU hyperparameter grid at the $1.0$\,s horizon on the seed-0 split. "
        r"Validation loss per scenario, then the mean validation loss, mean "
        r"validation top-1 (\%), and mean rank of validation loss. Bold marks the "
        r"selected setting.",
        "@{}cc" + "c" * len(scen) + "ccc@{}",
        ["Hidden & lr & " + " & ".join(f"S{int(s)}" for s in scen)
         + r" & Mean & Top-1 & Rank \\"],
        rows, pre=[r"\setlength{\tabcolsep}{2.5pt}", r"\footnotesize"]))


def table_hyper():
    """Hyperparameters read from the model constructors, not typed by hand."""
    import inspect
    import models as M
    rf_res, rf_flat, knn = M.make_rf_residual(0), M.make_rf(0), M.make_knn(0)
    base = M.MLPBase
    h_mlp = inspect.signature(M.MTLFactorised.__init__).parameters["hidden"].default
    h_flat = inspect.signature(M.MLPSingle.__init__).parameters["hidden"].default
    cfg = json.loads((RES / "gru_config.json").read_text())

    def rf_desc(est):
        p = est.get_params()
        return f"{p['n_estimators']} trees, min.\\ leaf {p['min_samples_leaf']}"

    def lr_tex(x):
        e = int(np.floor(np.log10(x)))
        m = x / 10 ** e
        return (f"$10^{{{e}}}$" if abs(m - 1) < 1e-9
                else f"${m:g}\\times10^{{{e}}}$")

    opt = (f"Adam, lr {lr_tex(base.lr)}, weight decay {lr_tex(base.wd)}, batch "
           f"{base.bs}, $\\le${base.epochs} epochs, early stop")
    rows = [
        rf"{R.label('kNN')} & $k={knn.est.get_params()['n_neighbors']}$, "
        rf"{knn.est.get_params()['weights']}-weighted & n/a \\",
        rf"{R.label('Random forest (flat)')} & {rf_desc(rf_flat.est)} & n/a \\",
        rf"{R.label('Random forest (residual)')} & face: {rf_desc(rf_res.face_est)}; "
        rf"offset: {rf_desc(rf_res.delta_est)} & n/a \\",
        rf"{R.label('MLP single task')} & 2 layers $\times$ {h_flat}, dropout 0.1 "
        rf"& {opt} \\",
        rf"{R.label('MTL factorised (ours)')} & 2 layers $\times$ {h_mlp}, dropout "
        rf"0.1 & {opt} \\",
        rf"{R.label('GRU factorised')} & GRU hidden {cfg['hidden']}, trunk 256 & "
        rf"as above, lr {lr_tex(cfg['lr'])} (tuned) \\",
    ]
    write("table_hyper.tex", table(
        "tab:hyper",
        r"Settings of the learned models, read from the released code. Only the "
        r"GRU was tuned, on validation data (Sec.~\ref{sec:dataset}).",
        r"@{}p{0.24\linewidth}p{0.34\linewidth}p{0.34\linewidth}@{}",
        [r"Model & Architecture & Training \\"], rows,
        pre=[r"\setlength{\tabcolsep}{3pt}", r"\footnotesize"]))


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def _log_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 3])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "3"])
    ax.set_xlabel("Prediction horizon (s)")


def fig_horizon():
    per = (load("horizon").groupby(["model", "horizon", "seed"])[["top1", "top5"]]
           .mean().reset_index())
    m, c = agg(per, ["model", "horizon"], ["top1", "top5"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, met, lab in zip(axes, ["top1", "top5"], ["Top-1", "Top-5"]):
        for n in R.headline(m.index.get_level_values(0)):
            col, mk, ls = R.style(n)
            hs = np.array(m.loc[n].index) * DT
            ax.errorbar(hs, 100 * m.loc[n][met], yerr=100 * c.loc[n][met],
                        color=col, marker=mk, ls=ls, ms=4, lw=1.4, capsize=2,
                        label=R.label_fig(n))
        _log_axis(ax)
        ax.set_ylabel(f"{lab} accuracy (%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_horizon.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_gain():
    """Paired margin of every residual learned model over the reference."""
    per = load("horizon").groupby(["model", "horizon", "seed"])["top1"].mean()
    piv = per.unstack("model")
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for n in R.residual(piv.columns):
        d = (piv[n] - piv[REF]).groupby("horizon")
        mm, cc = d.mean(), d.agg(ci95)
        col, mk, _ = R.style(n)
        ax.errorbar(np.array(mm.index) * DT, 100 * mm, yerr=100 * cc, marker=mk,
                    ms=4, lw=1.4, capsize=2, color=col, label=R.label_fig(n))
    ax.axhline(0, color="k", lw=1, ls=":")
    _log_axis(ax)
    ax.set_ylabel("Top-1 margin over persistence (pp)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_gain.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_topk():
    """Top-K accuracy at 1.0 s for every K logged in the main experiment."""
    w = load("within")
    ks = sorted(int(c[3:]) for c in w.columns if c.startswith("top") and c[3:].isdigit())
    m, c = pooled(w, [f"top{k}" for k in ks])
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for n in R.headline(m.index):
        col, mk, ls = R.style(n)
        ax.errorbar(ks, [100 * m.loc[n, f"top{k}"] for k in ks],
                    yerr=[100 * c.loc[n, f"top{k}"] for k in ks], color=col,
                    marker=mk, ls=ls, ms=4, lw=1.4, capsize=2, label=R.label_fig(n))
    ax.set_xlabel("Beams probed, $K$")
    ax.set_ylabel("Top-$K$ accuracy (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_topk.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_gain_perscenario():
    """Margin over persistence against horizon, one panel per scenario."""
    per = load("horizon").groupby(["model", "scenario", "horizon", "seed"])["top1"].mean()
    piv = per.unstack("model")
    scen = sorted(piv.index.get_level_values("scenario").unique())
    fig, axes = plt.subplots(1, len(scen), figsize=(7.2, 2.4), sharey=True)
    for ax, s in zip(axes, scen):
        sub = piv.xs(s, level="scenario")
        for n in R.residual(sub.columns):
            d = (sub[n] - sub[REF]).groupby("horizon")
            mm, cc = d.mean(), d.agg(ci95)
            col, mk, _ = R.style(n)
            ax.errorbar(np.array(mm.index) * DT, 100 * mm, yerr=100 * cc,
                        color=col, marker=mk, ms=3, lw=1.2, capsize=2,
                        label=R.label_fig(n))
        ax.axhline(0, color="k", lw=1, ls=":")
        _log_axis(ax)
        ax.set_title(f"S{int(s)}", fontsize=9)
    axes[0].set_ylabel("Top-1 margin over\npersistence (pp)")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_gain_perscenario.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_learncurve():
    df = pd.read_csv(RES / "learncurve.csv")
    per = df.groupby(["frac", "seed"]).agg(margin=("margin", "mean"),
                                           n=("n_train", "sum")).reset_index()
    g = per.groupby("frac")
    mm, cc, nn = g["margin"].mean(), g["margin"].agg(ci95), g["n"].mean()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    col, mk, _ = R.style(R.ANALYSIS_MODEL)
    ax.errorbar(100 * mm.index, 100 * mm, yerr=100 * cc, color=col, marker=mk,
                ms=4, lw=1.4, capsize=2)
    ax.axhline(0, color="k", lw=1, ls=":")
    ax.set_xlabel("Training sequences used (%)")
    ax.set_ylabel("Top-1 margin over\npersistence (pp)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_learncurve.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_window():
    df = pd.read_csv(RES / "window.csv")
    per = df.groupby(["t_x", "seed"])["margin"].mean().reset_index()
    g = per.groupby("t_x")["margin"]
    mm, cc = g.mean(), g.agg(ci95)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    col, mk, _ = R.style(R.ANALYSIS_MODEL)
    ax.errorbar(mm.index, 100 * mm, yerr=100 * cc, color=col, marker=mk, ms=4,
                lw=1.4, capsize=2)
    ax.axhline(0, color="k", lw=1, ls=":")
    ax.set_xticks(list(mm.index))
    ax.set_xlabel("History window $T_x$ (samples)")
    ax.set_ylabel("Top-1 margin over\npersistence (pp)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_window.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_confidence():
    """Left: reliability of top-1 confidence. Right: hit rate against the mean
    number of beams probed, for fixed-K and confidence-adaptive budgets."""
    cal = pd.read_csv(RES / "calibration.csv")
    ad = pd.read_csv(RES / "adaptive.csv")
    fx = pd.read_csv(RES / "fixedk.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for n, sub in cal.groupby("model"):
        b = sub.groupby("lo").apply(lambda t: pd.Series(dict(
            conf=np.average(t.conf, weights=t.n), acc=np.average(t.acc, weights=t.n))),
            include_groups=False)
        col, mk, _ = R.style(n)
        ax.plot(100 * b.conf, 100 * b.acc, color=col, marker=mk, ms=4, lw=1.4,
                label=R.label_fig(n))
    ax.plot([0, 100], [0, 100], "k:", lw=1)
    ax.set_xlabel("Predicted top-1 confidence (%)")
    ax.set_ylabel("Observed top-1 accuracy (%)")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    kmax = 12
    for n, sub in fx[fx.k <= kmax].groupby("model"):
        f = sub.groupby("k")["hit"].mean()
        col, mk, _ = R.style(n)
        ax.plot(f.index, 100 * f, color=col, ls="-" if n != REF else "--",
                lw=1.2, label=f"{R.label_fig(n)}, fixed $K$")
    for n, sub in ad.groupby("model"):
        a = sub.groupby("tau")[["mean_k", "hit"]].mean()
        a = a[a.mean_k <= kmax]
        col, mk, _ = R.style(n)
        ax.plot(a.mean_k, 100 * a.hit, color=col, marker=mk, ls="none", ms=5,
                label=f"{R.label_fig(n)}, adaptive")
    ax.set_xlabel("Mean beams probed")
    ax.set_ylabel("Best beam found (%)")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_confidence.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_stratified():
    df = pd.read_csv(RES / "stratified.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    titles = {"speed": "Relative speed (m/s)", "range": "Inter-vehicle range (m)"}
    for ax, var in zip(axes, ("speed", "range")):
        per = (df[df["var"] == var].groupby(["bucket", "seed"])
               .agg(margin=("margin", "mean"), lo=("lo", "first"),
                    hi=("hi", "first")).reset_index())
        g = per.groupby("bucket")
        mm, cc = g["margin"].mean(), g["margin"].agg(ci95)
        labels = [f"{int(lo)}--{int(hi)}" if hi < 1e8 else f">{int(lo)}"
                  for lo, hi in zip(g["lo"].first(), g["hi"].first())]
        x = np.arange(len(mm))
        ax.bar(x, 100 * mm.values, yerr=100 * cc.values, capsize=3, width=0.6,
               color=["tab:red" if v >= 0 else "tab:gray" for v in mm])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel(titles[var])
        ax.set_ylabel("Top-1 margin over\npersistence (pp)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"fig_stratified.{ext}", bbox_inches="tight")
    plt.close(fig)


def stratified_summary():
    """Per-bucket margin with a 95% CI over seeds, and a readable description."""
    df = pd.read_csv(RES / "stratified.csv")
    unit = {"speed": "m/s", "range": "m"}
    name = {"speed": "relative speed", "range": "distance between the vehicles"}
    rows = []
    for (var, b), sub in df.groupby(["var", "bucket"]):
        per = sub.groupby("seed")["margin"].mean()
        lo, hi = sub["lo"].iloc[0], sub["hi"].iloc[0]
        span = (f"above {lo:g}\\,{unit[var]}" if hi > 1e8
                else f"between {lo:g} and {hi:g}\\,{unit[var]}")
        rows.append(dict(var=var, bucket=b, margin=per.mean(), ci=ci95(per),
                         desc=f"{name[var]} {span}"))
    st = pd.DataFrame(rows)
    st["excludes_zero"] = st.margin.abs() > st.ci
    return st


def probe_crossovers():
    """Where the strongest model's probing lists beat persistence, and where the
    confidence-adaptive budget beats a fixed budget with the same mean probes.

    The fixed-K hit curve is interpolated linearly at the adaptive budget's mean
    number of probes, so both are compared at exactly the same average cost.
    """
    sm = R.ANALYSIS_MODEL
    fx = pd.read_csv(RES / "fixedk.csv").groupby(["model", "k"])["hit"].mean()
    d = fx.loc[sm] - fx.loc[REF]
    ahead = d > 0
    ks = list(d.index)
    cross = next((k for k in ks if not ahead[k]), None)
    single_k = cross is not None and ahead[:cross - 1].all() and (~ahead[cross - 1:]).all()

    ad = (pd.read_csv(RES / "adaptive.csv").groupby(["model", "tau"])
          [["mean_k", "hit"]].mean().loc[sm])
    curve = fx.loc[sm]
    diff = {}
    for tau, r in ad.iterrows():
        lo = int(np.floor(r.mean_k))
        f = curve[lo] + (r.mean_k - lo) * (curve[lo + 1] - curve[lo])
        diff[tau] = (r.hit - f, r.mean_k, r.hit)
    taus = sorted(diff)
    better = [diff[t][0] > 0 for t in taus]
    switch = next((t for t, b in zip(taus, better) if b), None)
    i = taus.index(switch) if switch is not None else len(taus)
    single_tau = switch is not None and not any(better[:i]) and all(better[i:])
    return dict(cross_k=cross, single_k_crossing=bool(single_k),
                max_gap_after=float(-d[cross:].min()) if cross else 0.0,
                switch_tau=switch, single_tau_switch=bool(single_tau),
                switch_hit=diff[switch][2] if switch else None,
                switch_k=diff[switch][1] if switch else None,
                adapt_max_gain=max(v[0] for v in diff.values()),
                adapt_max_loss=-min(v[0] for v in diff.values()),
                adapt_loss_k=diff[min(diff, key=lambda t: diff[t][0])][1])


def claims_check():
    """Test every qualitative statement the paper makes against the results.

    Each claim names the passage it supports. A FAIL means the sentence in the
    manuscript is no longer true and must be rewritten, not that the check
    should be loosened.
    """
    best = selected_model()
    claims = []

    def claim(where, text, ok):
        claims.append((bool(ok), where, text))

    w, _ = pooled(load("within"), ["top1", "top5", "acc_array"])
    flat = [n for n in R.learned(w.index) if R.MODELS[n]["param"] == "flat"]
    for n in flat:
        bb = R.MODELS[n].get("backbone")
        twin = [r for r in R.residual(w.index) if R.MODELS[r].get("backbone") == bb]
        for r in twin:
            claim("Sec. res_main", f"{R.prose(n)} below {R.prose(r)} at 1.0 s",
                  w.loc[n, "top1"] < w.loc[r, "top1"])
        claim("Sec. res_main", f"{R.prose(n)} below persistence at 1.0 s",
              w.loc[n, "top1"] < w.loc[REF, "top1"])
    claim("Protocol", "supplementary analyses used the strongest learned model",
          best == R.ANALYSIS_MODEL)

    per = load("horizon").groupby(["model", "horizon", "seed"])["top1"].mean()
    p1 = per.unstack("model")
    d = (p1[best] - p1[REF]).groupby("horizon")
    mg, ci = d.mean(), d.agg(ci95)
    hs = sorted(mg.index)
    claim("Sec. res_horizon", "strongest model beats persistence at the shortest "
          "horizon (CI excludes 0)", mg[hs[0]] - ci[hs[0]] > 0)
    claim("Sec. res_horizon", "persistence beats the strongest model at the "
          "longest horizon (CI excludes 0)", mg[hs[-1]] + ci[hs[-1]] < 0)
    for n in R.learned(p1.columns):
        dd = (p1[n] - p1[REF]).groupby("horizon").mean()
        claim("Sec. res_horizon", f"{R.prose(n)}: margin at the longest horizon is "
              f"no larger than at the shortest", dd[hs[-1]] <= dd[hs[0]])
    for n in R.residual(p1.columns):
        if n == best:
            continue
        below = ((p1[n] - p1[best]).groupby("horizon").mean() < 0).all()
        claim("Sec. res_horizon", f"{R.prose(n)} below the {R.prose(best)} at every "
              f"horizon", below)
    dfl = RES / "gru_within_default_h128_lr1e-3.csv"
    if dfl.exists():
        t_ = pd.read_csv(RES / "gru_within.csv").set_index(["scenario", "seed"])
        d0 = pd.read_csv(dfl).set_index(["scenario", "seed"])
        cm_ = t_.index.intersection(d0.index)
        eff = (t_.loc[cm_, "top1"] - d0.loc[cm_, "top1"]).groupby("seed").mean()
        claim("Sec. res_horizon", "GRU tuning effect at 1.0 s is not detectable "
              "(CI includes 0)", abs(eff.mean()) <= ci95(eff))
    ps_h = (load("horizon").groupby(["model", "scenario", "horizon", "seed"])["top1"]
            .mean().unstack("model"))
    first_nonpos = []
    for s_, sub in ps_h.groupby(level="scenario"):
        mg_s = (sub[best] - sub[REF]).groupby(level="horizon").mean()
        first_nonpos.append(next((h for h in sorted(mg_s.index) if mg_s[h] <= 0), None))
    claim("Sec. res_perscenario", "horizon at which the strongest model's margin "
          "first reaches zero or below differs between scenarios",
          len(set(first_nonpos)) > 1)
    recurrent = [n for n in R.residual(p1.columns)
                 if R.MODELS[n].get("backbone") == "GRU"]
    for n in recurrent:
        gm = (p1[n] - p1[REF]).groupby("horizon")
        m_, c_ = gm.mean(), gm.agg(ci95)
        claim("Sec. res_horizon", "residual GRU beats persistence at the shortest "
              "horizon (CI excludes 0)", m_[hs[0]] - c_[hs[0]] > 0)
        wp = load("within").pivot_table(index=["scenario", "seed"],
                                        columns="model", values="top1")
        dd = (wp[n] - wp[REF]).groupby("seed").mean()
        claim("Sec. res_horizon", "residual GRU is not better than persistence at "
              "1.0 s in the five-seed main results (mean <= 0)", dd.mean() <= 0)
        claim("Sec. res_horizon", "residual GRU is significantly below persistence "
              "at some horizon", any(m_[h] + c_[h] < 0 for h in hs))
    for n in R.residual(w.index):
        bb = R.MODELS[n].get("backbone")
        twin = [f for f in flat if R.MODELS[f].get("backbone") == bb]
        for f in twin:
            claim("Contributions", f"{R.prose(n)} more accurate than {R.prose(f)} "
                  f"at 1.0 s", w.loc[n, "top1"] > w.loc[f, "top1"])
    claim("Contributions", "the strongest learned model uses the residual "
          "factorisation", R.MODELS[best]["param"] == "residual")

    cx = load("cross")
    cm, _ = pooled(cx[cx["horizon"] == H_MAIN], ["top1", "top5"])
    claim("Sec. res_cross", "held out: strongest model within 1 point of "
          "persistence at top-1", abs(cm.loc[best, "top1"] - cm.loc[REF, "top1"]) < 0.01)
    claim("Sec. res_cross", "held out: strongest model ahead of persistence at "
          "top-5", cm.loc[best, "top5"] > cm.loc[REF, "top5"])
    held = int(cx["scenario"].iloc[0].split("->")[-1])
    wsc = (load("within").groupby(["model", "scenario", "seed"])["top1"].mean()
           .groupby(["model", "scenario"]).mean())
    claim("Sec. res_cross", "training on other drives does not reduce the margin "
          "on the held-out scenario",
          (cm.loc[best, "top1"] - cm.loc[REF, "top1"])
          >= (wsc.loc[(best, held)] - wsc.loc[(REF, held)]))

    ab = pd.read_csv(RES / "ablation.csv").groupby("groups")["top1"].mean()
    claim("Sec. res_ablation", "history alone beats geometry alone",
          ab["history"] > ab["geometry"])
    claim("Sec. res_ablation", "history alone beats power alone",
          ab["history"] > ab["power"])

    lk = pd.read_csv(RES / "leakage.csv").groupby("protocol")[["top1", "top5"]].mean()
    claim("Sec. res_leak", "random split inflates top-1 and top-5",
          (lk.loc["random"] > lk.loc["sequence"]).all())

    st = stratified_summary()
    claim("Sec. res_signif", "stratified margin changes sign across groups",
          st.margin.min() < 0 < st.margin.max())
    claim("Sec. discussion", "no stratified interval excludes zero",
          int(st.excludes_zero.sum()) == 0)

    lc = pd.read_csv(RES / "learncurve.csv").groupby("frac")["margin"].mean()
    claim("Sec. res_data", "margin increases at every step of training-set size",
          bool((lc.diff().dropna() > 0).all()))
    claim("Sec. res_data", "margin is still rising between the last two sizes",
          lc.iloc[-1] > lc.iloc[-2])
    wd = (pd.read_csv(RES / "window.csv").groupby(["t_x", "seed"])["margin"].mean()
          .groupby("t_x"))
    wmn, wci = wd.mean(), wd.agg(ci95)
    tx = sorted(wmn.index)
    claim("Sec. res_window", "the shortest window is the worst",
          wmn.idxmin() == tx[0])
    claim("Sec. res_window", "longer windows are within each other's CIs",
          (max(wmn[t] for t in tx[1:]) - min(wmn[t] for t in tx[1:]))
          < min(wci[t] for t in tx[1:]))
    cal = pd.read_csv(RES / "calibration.csv")
    for n, sub in cal.groupby("model"):
        b = sub.groupby("lo").apply(lambda t: pd.Series(dict(
            gap=abs(np.average(t.acc, weights=t.n) - np.average(t.conf, weights=t.n)),
            n=t.n.sum())), include_groups=False)
        claim("Sec. res_conf", f"{R.prose(n)}: calibration gap below 10 points in "
              f"every bin with at least 1000 samples",
              (b[b.n >= 1000].gap < 0.10).all())
    fk = probe_crossovers()
    claim("Sec. res_conf", "fixed-K: strongest model ahead of persistence below "
          "one crossover K and not ahead at or above it (single crossing)",
          fk["single_k_crossing"])
    claim("Sec. res_conf", "adaptive vs fixed at equal mean probes: worse below "
          "one target and better at or above it (single switch)",
          fk["single_tau_switch"])

    aud = json.load(open(RES / "audit.json"))
    claim("Sec. discussion", "best beam unchanged between consecutive samples "
          "more than half the time in every scenario",
          all(r["beam_change_rate"] < 0.5 for r in aud))

    if (RES / "complexity.json").exists():
        c = {r["model"]: r for r in json.loads(
            (RES / "complexity.json").read_text())["rows"]}
        for n in R.residual(c):
            bb = R.MODELS[n].get("backbone")
            twin = [f for f in flat if R.MODELS[f].get("backbone") == bb and f in c]
            for f in twin:
                claim("Sec. res_complexity", f"{R.prose(n)} smaller than {R.prose(f)}",
                      c[n]["params"] < c[f]["params"])

    lines = [f"{'PASS' if ok else 'FAIL'}  [{where}] {text}" for ok, where, text in claims]
    (RES / "claims_check.txt").write_text("\n".join(lines) + "\n")
    n_fail = sum(not ok for ok, _, _ in claims)
    print(f"claims check: {len(claims) - n_fail}/{len(claims)} pass")
    for line in lines:
        if line.startswith("FAIL"):
            print("  " + line)
    return n_fail


# --------------------------------------------------------------------------
# macros quoted in the running text
# --------------------------------------------------------------------------
def numbers():
    out = {}

    def word(h):
        return f"{h*DT:.1f}"

    def scen_list(ss):
        ss = [str(int(s)) for s in ss]
        if not ss:
            return "none"
        return ss[0] if len(ss) == 1 else ", ".join(ss[:-1]) + " and " + ss[-1]

    best = selected_model()
    out["BestModelName"] = R.prose(best)

    # number of seeds behind each experiment, read from the data
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}

    def nseeds(path):
        return words.get(int(pd.read_csv(RES / path)["seed"].nunique()), "several")
    out["SeedsMain"] = nseeds("within.csv")
    out["SeedsHorizon"] = nseeds("horizon.csv")
    out["SeedsLeak"] = nseeds("leakage.csv")
    for key, f in (("SeedsLearn", "learncurve.csv"), ("SeedsWindow", "window.csv"),
                   ("SeedsConf", "adaptive.csv"), ("SeedsStrat", "stratified.csv")):
        if (RES / f).exists():
            out[key] = nseeds(f)
    out["AnalysisModelName"] = R.prose(R.ANALYSIS_MODEL)
    if best != R.ANALYSIS_MODEL:
        print(f"!! WARNING: strongest learned model is now '{best}', but the "
              f"supplementary analyses were run with '{R.ANALYSIS_MODEL}'. "
              f"Re-run run_extra.py and the leakage stage with '{best}'.")

    # ---- horizon sweep: paired margins of every learned model ------------
    per = (load("horizon").groupby(["model", "horizon", "seed"])
           [["top1", "top5", "acc_array"]].mean())
    p1, p5, pA = (per[k].unstack("model") for k in ("top1", "top5", "acc_array"))
    g1, g5, gA = (p.groupby("horizon").mean() for p in (p1, p5, pA))
    hs = list(g1.index)

    def margin(piv, n):
        d = piv[n] - piv[REF]
        return d.groupby("horizon").mean(), d.groupby("horizon").agg(ci95)

    gain, gci = margin(p1, best)
    gain5, gci5 = margin(p5, best)

    out["PersOneStepTopOne"] = f"{100*g1.loc[1, REF]:.1f}"
    out["PersOneStepTopFive"] = f"{100*g5.loc[1, REF]:.1f}"
    out["BestOneStepTopOne"] = f"{100*g1.loc[1, best]:.1f}"
    out["BestOneStepTopFive"] = f"{100*g5.loc[1, best]:.1f}"
    out["PersGapOneStep"] = f"{100*(g1.loc[1, best]-g1.loc[1, REF]):.1f}"
    out["AoAOneStepTopOne"] = f"{100*g1.loc[1, GEO]:.1f}"
    out["AoAGapOneStep"] = f"{100*(g1.loc[1, GEO]-g1.loc[1, REF]):.0f}"

    for h in hs:
        w = HWORD.get(int(h), f"H{int(h)}")
        out[f"GainH{w}"] = f"{100*gain.loc[h]:+.2f}"
        out[f"GainCIH{w}"] = f"{100*gci.loc[h]:.2f}"
        out[f"GainFiveH{w}"] = f"{100*gain5.loc[h]:+.2f}"
        out[f"GainFiveCIH{w}"] = f"{100*gci5.loc[h]:.2f}"
        out[f"TopOneH{w}"] = f"{100*g1.loc[h, best]:.1f}"
        out[f"PersTopOneH{w}"] = f"{100*g1.loc[h, REF]:.1f}"
        out[f"SecondsH{w}"] = word(h)

    out["MinGain"] = f"{100*gain.min():+.2f}"
    out["MinGainSeconds"] = word(gain.idxmin())
    h_peak = gain.idxmax()
    out["PeakGain"] = f"{100*gain.loc[h_peak]:+.2f}"
    out["PeakGainCI"] = f"{100*gci.loc[h_peak]:.2f}"
    out["PeakGainSeconds"] = word(h_peak)
    null = [h for h in hs if gain.loc[h] - gci.loc[h] <= 0]
    out["FirstNullSeconds"] = word(min(null)) if null else "n/a"
    neg = [h for h in hs if gain.loc[h] + gci.loc[h] < 0]
    out["PersWinsSeconds"] = word(min(neg)) if neg else "n/a"
    if neg:
        out["PersWinsGain"] = f"{100*gain.loc[min(neg)]:+.2f}"
        out["PersWinsGainCI"] = f"{100*gci.loc[min(neg)]:.2f}"
    h5 = gain5.idxmax()
    out["PeakGainFive"] = f"{100*gain5.loc[h5]:+.2f}"
    out["PeakGainFiveCI"] = f"{100*gci5.loc[h5]:.2f}"
    out["PeakGainFiveSeconds"] = word(h5)
    out["MaxHorizonSeconds"] = word(max(hs))
    out["FaceAccOneStep"] = f"{100*gA.loc[1, best]:.1f}"
    out["FaceAccMaxHorizon"] = f"{100*gA.loc[max(hs), best]:.1f}"

    # Envelope: the largest mean margin ANY learned model achieves at ANY horizon.
    env = {}
    for n in R.learned(p1.columns):
        mg, _ = margin(p1, n)
        env[n] = (mg.max(), mg.idxmax())
    n_env = max(env, key=lambda k: env[k][0])
    out["MaxAnyLearnedMargin"] = f"{100*env[n_env][0]:.1f}"
    out["MaxAnyLearnedModel"] = R.prose(n_env)
    out["MaxAnyLearnedSeconds"] = word(env[n_env][1])

    # Per-model margins at the shortest and main horizons (e.g. for the GRU).
    for n in R.learned(p1.columns):
        mg, ci = margin(p1, n)
        neg_n = [h for h in hs if mg.loc[h] + ci.loc[h] < 0]
        out[f"{R.mid(n)}FirstNegSeconds"] = word(min(neg_n)) if neg_n else "n/a"
        if neg_n:
            out[f"{R.mid(n)}FirstNegGain"] = f"{100*mg.loc[min(neg_n)]:+.2f}"
            out[f"{R.mid(n)}FirstNegCI"] = f"{100*ci.loc[min(neg_n)]:.2f}"
        out[f"{R.mid(n)}GainHOne"] = f"{100*mg.loc[1]:+.2f}"
        out[f"{R.mid(n)}GainCIHOne"] = f"{100*ci.loc[1]:.2f}"
        out[f"{R.mid(n)}GainHTen"] = f"{100*mg.loc[H_MAIN]:+.2f}"
        out[f"{R.mid(n)}GainCIHTen"] = f"{100*ci.loc[H_MAIN]:.2f}"
        out[f"{R.mid(n)}PeakGain"] = f"{100*mg.max():+.2f}"

    # ---- 1.0 s operating point ------------------------------------------
    w = load("within")
    # paired 1.0 s margins from the main five-seed experiment (Table main); the
    # 1.0 s statements quote the main experiment so they match Table main
    wp = w.pivot_table(index=["scenario", "seed"], columns="model", values="top1")
    for n in R.learned(wp.columns):
        dd = (wp[n] - wp[REF]).groupby("seed").mean()
        out[f"{R.mid(n)}MainMargin"] = f"{100*dd.mean():+.2f}"
        out[f"{R.mid(n)}MainMarginCI"] = f"{100*ci95(dd):.2f}"
    m, _ = pooled(w, ["top1", "acc_array", "eta5_lo", "eta5_up",
                      "face_pen_when_wrong_db", "outage1_up", "outage5_up"])
    out["MainBestTopOne"] = f"{100*m.loc[best,'top1']:.1f}"
    out["MainPersTopOne"] = f"{100*m.loc[REF,'top1']:.1f}"
    out["MainFaceAcc"] = f"{100*m.loc[best,'acc_array']:.1f}"
    out["MainEtaFiveLo"] = f"{100*m.loc[best,'eta5_lo']:.1f}"
    out["MainEtaFiveUp"] = f"{100*m.loc[best,'eta5_up']:.1f}"
    out["MainFacePenalty"] = f"{abs(m.loc[best,'face_pen_when_wrong_db']):.1f}"
    out["OutageOneUpBest"] = f"{100*m.loc[best,'outage1_up']:.0f}"
    out["OutageFiveUpBest"] = f"{100*m.loc[best,'outage5_up']:.0f}"
    out["OverheadFiveReduction"] = f"{100*(1-5/256):.1f}"

    ps = (w.groupby(["model", "scenario", "seed"])[["top1", "top5", "acc_array"]]
          .mean().groupby(["model", "scenario"]).mean())
    ref1 = ps.loc[REF, "top1"]
    s_hard = ref1.idxmin()
    out["HardScenario"] = str(int(s_hard))
    out["PersTopOneHard"] = f"{100*ref1.loc[s_hard]:.1f}"
    out["PersTopOneOthersLo"] = f"{100*ref1.drop(s_hard).min():.0f}"
    out["PersTopOneOthersHi"] = f"{100*ref1.drop(s_hard).max():.0f}"
    hardest_for = [n for n in R.headline(ps.index.get_level_values(0))
                   if ps.loc[n, "top1"].idxmin() == s_hard]
    out["HardForAllHeadline"] = ("every model in Table~\\ref{tab:perscenario}"
                                 if len(hardest_for) == len(R.headline(
                                     ps.index.get_level_values(0)))
                                 else "persistence")
    d5 = ps.loc[best, "top5"] - ps.loc[REF, "top5"]
    s5 = d5.idxmax()
    out["BestTopFiveGainScenario"] = str(int(s5))
    out["BestTopFiveThere"] = f"{100*ps.loc[(best, s5), 'top5']:.1f}"
    out["PersTopFiveThere"] = f"{100*ps.loc[(REF, s5), 'top5']:.1f}"
    behind = [s for s in ref1.index if ps.loc[(best, s), "top1"] < ref1.loc[s]]
    out["BestBehindScenarios"] = scen_list(behind)
    out["BestBehindCount"] = str(len(behind))
    face_models = [REF] + R.residual(ps.index.get_level_values(0))
    out["FaceMinScenario"] = (
        f"{100*min(ps.loc[(n, s), 'acc_array'] for n in face_models for s in ref1.index):.0f}")

    # ---- held-out scenario ----------------------------------------------
    cx = load("cross")
    cm, _ = pooled(cx[cx["horizon"] == H_MAIN], ["top1", "top5"])
    out["CrossPersTopOne"] = f"{100*cm.loc[REF,'top1']:.1f}"
    out["CrossBestTopOne"] = f"{100*cm.loc[best,'top1']:.1f}"
    out["CrossPersTopFive"] = f"{100*cm.loc[REF,'top5']:.1f}"
    out["CrossBestTopFive"] = f"{100*cm.loc[best,'top5']:.1f}"
    held = int(cx["scenario"].iloc[0].split("->")[-1])     # e.g. "36-38->39"
    out["HeldScenario"] = str(held)
    out["CrossBestMargin"] = f"{100*(cm.loc[best,'top1']-cm.loc[REF,'top1']):+.1f}"
    out["WithinHeldMargin"] = (
        f"{100*(ps.loc[(best, held), 'top1']-ps.loc[(REF, held), 'top1']):+.1f}")

    # ---- splitting method ------------------------------------------------
    lk = pd.read_csv(RES / "leakage.csv").groupby("protocol")["top1"].mean()
    leak = lk.loc["random"] - lk.loc["sequence"]
    out["LeakInflationTopOne"] = f"{100*leak:.1f}"
    out["LeakToGainRatio"] = f"{leak/env[n_env][0]:.0f}"

    # ---- supplementary analyses -----------------------------------------
    if (RES / "ablation.csv").exists():
        am = pd.read_csv(RES / "ablation.csv").groupby("groups")["top1"].mean()
        full = max(am.index, key=lambda g: g.count("+"))
        out["AblHistoryTopOne"] = f"{100*am.loc['history']:.1f}"
        out["AblGeometryTopOne"] = f"{100*am.loc['geometry']:.1f}"
        out["AblPowerTopOne"] = f"{100*am.loc['power']:.1f}"
        out["AblAllTopOne"] = f"{100*am.loc[full]:.1f}"
        out["AblHistoryGain"] = f"{100*(am.loc[full]-am.loc['history']):.1f}"

    if (RES / "mcnemar.csv").exists():
        mc = pd.read_csv(RES / "mcnemar.csv")
        sig = mc[(mc.p_value < 0.05) & (mc.model_acc > mc.pers_acc)]
        rev = mc[(mc.p_value < 0.05) & (mc.model_acc < mc.pers_acc)]
        out["McSigWin"] = str(len(sig))
        out["McReversed"] = str(len(rev))
        out["McNull"] = str(int((mc.p_value >= 0.05).sum()))
        out["McTotal"] = str(len(mc))
        out["McSigScenarios"] = scen_list(sig.scenario)
        out["McReversedScenarios"] = scen_list(rev.scenario)
        # Does a Bonferroni correction for the number of scenarios change any
        # of the significance calls?
        bonf = 0.05 / len(mc)
        same = ((mc.p_value < 0.05) == (mc.p_value < bonf)).all()
        out["McBonfAlpha"] = f"{bonf:.4f}"
        out["McBonfVerdict"] = ("does not change any of these conclusions" if same
                                else "changes at least one of these conclusions")

    # GRU hyperparameters chosen on validation data, and what the choice did on
    # test data relative to the defaults (paired over identical cells)
    if (RES / "gru_config.json").exists():
        cfg = json.loads((RES / "gru_config.json").read_text())
        out["GRUHidden"] = str(cfg["hidden"])
        out["GRULr"] = f"{cfg['lr']:.0e}".replace("e-0", "\\times10^{-") + "}"
        dfl = RES / "gru_within_default_h128_lr1e-3.csv"
        if dfl.exists():
            t = pd.read_csv(RES / "gru_within.csv").set_index(["scenario", "seed"])
            d0 = pd.read_csv(dfl).set_index(["scenario", "seed"])
            common = t.index.intersection(d0.index)
            eff = (t.loc[common, "top1"] - d0.loc[common, "top1"]).groupby("seed").mean()
            out["GRUTuneEffect"] = f"{100*eff.mean():+.1f}"
            out["GRUTuneCI"] = f"{100*ci95(eff):.1f}"

    # ---- learning curve, window length, confidence -----------------------
    if (RES / "learncurve.csv").exists():
        lc = pd.read_csv(RES / "learncurve.csv")
        g = lc.groupby(["frac", "seed"])["margin"].mean().groupby("frac")
        lm, lci = g.mean(), g.agg(ci95)
        fr = sorted(lm.index)
        out["LCMarginLow"] = f"{100*lm[fr[0]]:+.1f}"
        out["LCMarginLowCI"] = f"{100*lci[fr[0]]:.1f}"
        out["LCFracLow"] = f"{100*fr[0]:.0f}"
        out["LCMarginHalf"] = f"{100*lm[0.5]:+.1f}"
        out["LCMarginFull"] = f"{100*lm[fr[-1]]:+.1f}"
        out["LCMarginFullCI"] = f"{100*lci[fr[-1]]:.1f}"
        out["LCLastStep"] = f"{100*(lm[fr[-1]]-lm[fr[-2]]):.1f}"

    if (RES / "window.csv").exists():
        wd = pd.read_csv(RES / "window.csv")
        g = wd.groupby(["t_x", "seed"])["margin"].mean().groupby("t_x")
        wm_, wc_ = g.mean(), g.agg(ci95)
        tx = sorted(wm_.index)
        out["WinShortTx"] = str(int(tx[0]))
        out["WinShortMargin"] = f"{100*wm_[tx[0]]:+.1f}"
        out["WinShortCI"] = f"{100*wc_[tx[0]]:.1f}"
        longer = [t for t in tx if t > tx[0]]
        out["WinLongerList"] = ", ".join(str(int(t)) for t in longer[:-1]) + \
            f" and {int(longer[-1])}"
        out["WinLongerLo"] = f"{100*min(wm_[t] for t in longer):+.1f}"
        out["WinLongerHi"] = f"{100*max(wm_[t] for t in longer):+.1f}"
        out["WinMaxCI"] = f"{100*max(wc_[t] for t in longer):.1f}"

    if (RES / "fixedk.csv").exists():
        fx = pd.read_csv(RES / "fixedk.csv").groupby(["model", "k"])["hit"].mean()
        ad = pd.read_csv(RES / "adaptive.csv").groupby(["model", "tau"])[
            ["mean_k", "hit"]].mean()
        target = 0.90
        out["ProbeTarget"] = f"{100*target:.0f}"

        def k_fixed(n):
            s = fx.loc[n]
            ks = list(s.index)
            for k0, k1 in zip(ks[:-1], ks[1:]):
                if s[k0] < target <= s[k1]:
                    return k0 + (target - s[k0]) / (s[k1] - s[k0])
            return float("nan")

        def k_adapt(n):
            a = ad.loc[n].sort_values("mean_k")
            for (k0, h0), (k1, h1) in zip(a.values[:-1], a.values[1:]):
                if h0 < target <= h1:
                    return k0 + (target - h0) * (k1 - k0) / (h1 - h0)
            return float("nan")

        sm = R.ANALYSIS_MODEL
        out["ProbePers"] = f"{k_fixed(REF):.1f}"
        out["ProbeFixedBest"] = f"{k_fixed(sm):.1f}"
        out["ProbeAdaptBest"] = f"{k_adapt(sm):.1f}"
        out["ProbeSavingVsPers"] = f"{100*(1-k_adapt(sm)/k_fixed(REF)):.0f}"
        gaps = (fx.loc[sm] - fx.loc[REF])
        out["FixedKMaxGain"] = f"{100*gaps.max():.1f}"
        out["FixedKMaxGainK"] = str(int(gaps.idxmax()))
        pc = probe_crossovers()
        out["FixedKCross"] = str(pc["cross_k"])
        out["FixedKGapAfter"] = f"{100*pc['max_gap_after']:.1f}"
        out["AdaptSwitchTau"] = f"{pc['switch_tau']:.2f}"
        out["AdaptSwitchHit"] = f"{100*pc['switch_hit']:.0f}"
        out["AdaptSwitchK"] = f"{pc['switch_k']:.1f}"
        out["AdaptMaxGain"] = f"{100*pc['adapt_max_gain']:.1f}"
        out["AdaptMaxLoss"] = f"{100*pc['adapt_max_loss']:.1f}"
        out["AdaptLossK"] = f"{pc['adapt_loss_k']:.1f}"

    if (RES / "calibration.csv").exists():
        cal = pd.read_csv(RES / "calibration.csv")
        for n, sub in cal.groupby("model"):
            b = sub.groupby("lo").apply(lambda t: pd.Series(dict(
                conf=np.average(t.conf, weights=t.n),
                acc=np.average(t.acc, weights=t.n), n=t.n.sum())),
                include_groups=False)
            b = b[b.n >= 1000]                  # ignore sparsely populated bins
            gap = (b.acc - b.conf)
            i = gap.abs().idxmax()
            out[f"{R.mid(n)}CalGap"] = f"{100*abs(gap[i]):.0f}"
            out[f"{R.mid(n)}CalGapConf"] = f"{100*b.conf[i]:.0f}"
            out[f"{R.mid(n)}CalGapDir"] = ("underconfident" if gap[i] > 0
                                          else "overconfident")

    # beam dynamics from the dataset audit (fraction of consecutive samples, within
    # a sequence, whose best beam is unchanged)
    aud = json.load(open(RES / "audit.json"))
    unchanged = [1 - r["beam_change_rate"] for r in aud]
    out["BeamUnchangedLo"] = f"{100*min(unchanged):.0f}"
    out["BeamUnchangedHi"] = f"{100*max(unchanged):.0f}"

    if (RES / "stratified.csv").exists():
        st = stratified_summary()
        sig = st[st.excludes_zero]
        out["StratTotal"] = str(len(st))
        out["StratSigCount"] = str(len(sig))
        out["StratMaxAbsMargin"] = f"{100*st.margin.abs().max():.1f}"
        out["StratChanceCount"] = f"{0.05*len(st):.1f}"
        if len(sig) == 1:
            r = sig.iloc[0]
            out["StratSigGroup"] = r.desc
            out["StratSigMargin"] = f"{100*r.margin:+.1f}"
            out["StratSigCI"] = f"{100*r.ci:.1f}"

    if (RES / "complexity.json").exists():
        c = {r["model"]: r for r in json.loads(
            (RES / "complexity.json").read_text())["rows"]}
        out["LatWorstUs"] = f"{1000*max(r['latency_ms'] for r in c.values()):.0f}"
        for n in R.learned(c):
            out[f"{R.mid(n)}Params"] = f"{c[n]['params']:,}".replace(",", "{,}")

    write("numbers.tex", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()])
    print(f"wrote numbers.tex with {len(out)} macros "
          f"(strongest learned model: {best})")
    return out


def summary():
    per = load("horizon").groupby(["model", "horizon", "seed"])["top1"].mean()
    piv = per.unstack("model")
    lines = ["Top-1 by horizon (mean over scenarios and seeds)",
             piv.groupby("horizon").mean().to_string(
                 float_format=lambda v: f"{v:.4f}")]
    for n in R.learned(piv.columns):
        d = (piv[n] - piv[REF]).groupby("horizon").mean()
        lines += [f"\nmargin of {n} over persistence (pp):",
                  (100 * d).to_string(float_format=lambda v: f"{v:+.2f}")]
    txt = "\n".join(lines)
    (RES / "summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    for fn in (table_scenarios, table_main, table_phy, table_horizon,
               table_cross, table_leakage, table_per_scenario, table_outage,
               table_ablation, table_mcnemar, table_complexity, table_hyper,
               table_perhorizon, table_grugrid,
               fig_horizon, fig_gain, fig_gain_perscenario, fig_stratified, fig_topk,
               fig_learncurve, fig_window, fig_confidence, numbers, summary,
               claims_check):
        fn()
    print("\nwrote:", sorted(p.name for p in RES.glob("table_*.tex")),
          sorted(p.name for p in RES.glob("fig_*.pdf")))
