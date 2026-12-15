"""Single source of truth for which models exist and what role each plays.

Tables, figures, and the macros quoted in the paper select models by these
attributes, never by listing names, so adding or removing a model cannot leave a
stale hard-coded choice behind.

role
    reference   the zero-cost policy every result is compared with
    classical   non-learned or count-based baselines (no sensing model)
    learned     sensing-aided models trained on the features of Sec. VI-A
param
    rule        no prediction target (fixed rule or lookup)
    flat        predicts one of the 256 overall beams directly
    residual    predicts the array face and the in-array offset from the
                current beam (the factorisation of Sec. IV)
"""
from __future__ import annotations

MODELS = {
    "Persistence": dict(role="reference", param="rule", id="Pers", prose="persistence",
                        label="Persistence", style=("k", "o", "-")),
    "Markov offset": dict(role="classical", param="rule", id="Markov", prose="Markov offset model",
                          label="Markov offset", style=("tab:brown", "x", ":")),
    "AoA LUT": dict(role="classical", param="rule", geometric=True, id="AoA", prose="direction lookup table",
                    label="AoA LUT", style=("tab:gray", "^", "--")),
    "kNN": dict(role="learned", param="flat", backbone="kNN", id="KNN", prose="nearest-neighbour classifier",
                label="kNN", style=("tab:olive", "P", ":")),
    "Random forest (flat)": dict(role="learned", param="flat", backbone="RF", id="RFflat", prose="flat random forest",
                                 label="RF, flat 256-way",
                                 style=("tab:pink", "s", ":")),
    "MLP single task": dict(role="learned", param="flat", backbone="MLP", id="MLPflat", prose="flat MLP",
                            label="MLP, flat 256-way",
                            style=("tab:cyan", "D", ":")),
    "Random forest (residual)": dict(role="learned", param="residual", backbone="RF", id="RFres", prose="residual random forest",
                                     label="RF, fact.\\ residual",
                                     style=("tab:red", "s", "-")),
    "MTL factorised (ours)": dict(role="learned", param="residual", backbone="MLP", id="MLPres", prose="residual MLP",
                                  label="MLP, fact.\\ residual",
                                  style=("tab:blue", "D", "-")),
    "GRU factorised": dict(role="learned", param="residual", backbone="GRU", id="GRUres", prose="residual GRU",
                           label="GRU, fact.\\ residual",
                           style=("tab:green", "v", "-")),
}

# Model used for the supplementary analyses that were run with one model
# (feature ablation, McNemar tests, stratification, leakage). make_tables checks
# that it is the strongest learned model under the selection rule below and
# warns loudly if a new result changes that.
ANALYSIS_MODEL = "Random forest (residual)"

ORDER = list(MODELS)


def reference():
    return next(n for n, m in MODELS.items() if m["role"] == "reference")


def geometric():
    return next(n for n, m in MODELS.items() if m.get("geometric"))


def learned(present=None):
    names = [n for n, m in MODELS.items() if m["role"] == "learned"]
    return [n for n in names if present is None or n in present]


def residual(present=None):
    names = [n for n, m in MODELS.items()
             if m["role"] == "learned" and m["param"] == "residual"]
    return [n for n in names if present is None or n in present]


def headline(present=None):
    """Models for the compact tables: the reference, the geometric baseline,
    and every learned model that uses the residual factorisation."""
    names = [reference(), geometric()] + residual()
    return [n for n in names if present is None or n in present]


def strongest_learned(pooled_top1):
    """Selection rule used throughout the paper.

    The strongest learned model is the learned model with the highest mean
    top-1 accuracy at the main (1.0 s) operating point, pooled over scenarios
    and seeds. The choice is made on test results, which can only overstate the
    benefit of learning; every comparison against persistence that uses this
    model is therefore conservative with respect to the paper's conclusion.
    """
    cands = {n: v for n, v in pooled_top1.items() if n in learned()}
    return max(cands, key=cands.get)


def label(name):
    return MODELS.get(name, {}).get("label", name)


def label_fig(name):
    return label(name).replace("\\ ", " ")


def prose(name):
    return MODELS.get(name, {}).get("prose", name)


def mid(name):
    """Letters-only identifier for LaTeX macro names."""
    return MODELS[name]["id"]


def style(name):
    return MODELS.get(name, {}).get("style", ("k", ".", "-"))
