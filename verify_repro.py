"""Independently re-derive a slice of the published results and diff it.

This is the check that the manuscript's numbers actually come from this code.
It re-runs one (scenario, seed) cell of the main experiment from the raw CSVs,
compares every metric against the stored within.csv row, and separately confirms
that each macro in numbers.tex can be recomputed from the result CSVs.

    python verify_repro.py --data-root <dir with scenario36..39.csv>

Exit status is non-zero if anything disagrees.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import data as D          # noqa: E402
import phy as PHY         # noqa: E402
from run_all import subset, evaluate, fit_all, score_of, H_MAIN  # noqa: E402

RES = pathlib.Path(__file__).parent / "results"
TOL = 1e-9


def recheck_cell(root, scenario, seed):
    """Re-run one cell of the main experiment and diff against within.csv."""
    stored = pd.read_csv(RES / "within.csv")
    stored = stored[(stored.scenario == scenario) & (stored.seed == seed)]
    if stored.empty:
        print(f"  no stored rows for S{scenario} seed{seed}")
        return False

    ds = D.assemble(root, scenarios=(scenario,), horizon=H_MAIN)
    d = ds[scenario]
    sigma2 = PHY.noise_floor(d["meta"]["P_next"], d["meta"]["Pmin_next"])
    m_tr, m_va, m_te = D.seq_split(d["meta"]["seq"], seed=seed)
    tr, va, te = subset(d, m_tr), subset(d, m_va), subset(d, m_te)

    ok = True
    metrics = ["top1", "top3", "top5", "acc_array", "eta5_lo", "eta5_up"]
    for name, mdl in fit_all(tr, va, seed).items():
        r = evaluate(score_of(mdl, name, te), te, sigma2)
        row = stored[stored.model == name]
        if row.empty:
            print(f"  {name}: missing from within.csv")
            ok = False
            continue
        row = row.iloc[0]
        diffs = {k: abs(r[k] - row[k]) for k in metrics if k in row}
        worst = max(diffs.values())
        flag = "OK " if worst < 1e-6 else "DIFF"
        if worst >= 1e-6:
            ok = False
        print(f"  {flag} {name:28s} max|delta|={worst:.2e}  "
              f"top1 rerun={r['top1']:.6f} stored={row['top1']:.6f}")
    return ok


def recheck_macros():
    """Confirm every macro in numbers.tex is reproducible from the CSVs."""
    import make_tables as MT

    txt = (RES / "numbers.tex").read_text()
    # Values may contain braces (e.g. the LaTeX thousands separator 148{,}736),
    # so match to the final brace on each line rather than the first.
    stored = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", txt,
                             re.MULTILINE))
    fresh = MT.numbers()

    ok = True
    missing = set(stored) - set(fresh)
    extra = set(fresh) - set(stored)
    for k in sorted(stored):
        if k not in fresh:
            continue
        if str(fresh[k]) != stored[k]:
            print(f"  DIFF {k}: file={stored[k]} recomputed={fresh[k]}")
            ok = False
    print(f"  {len(stored)} macros in numbers.tex, "
          f"{len(set(stored) & set(fresh))} recomputed identically")
    if missing:
        print(f"  macros not regenerated: {sorted(missing)}")
        ok = False
    if extra:
        print(f"  newly generated (not yet in file): {sorted(extra)}")
    return ok


def check_no_orphan_macros(tex_path):
    """Every macro the manuscript uses must exist in numbers.tex."""
    tex = pathlib.Path(tex_path).read_text(encoding="utf8")
    body = tex.split(r"\begin{document}", 1)[-1]
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}",
                             (RES / "numbers.tex").read_text()))
    # macros the paper defines itself (math shorthands) are not results macros
    local = set(re.findall(r"\\newcommand\{\\(\w+)\}", tex))
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)\b", body))
    suspect = {u for u in used if u in defined}
    orphan = {u for u in used
              if re.match(r"^(Gain|Peak|Pers|Main|Cross|Face|Leak|AoA|Best|"
                          r"First|Max|Seconds|TopOne)", u)
              and u not in defined and u not in local}
    print(f"  {len(suspect)} result macros used by the manuscript, "
          f"{len(orphan)} undefined")
    if orphan:
        print(f"  UNDEFINED: {sorted(orphan)}")
    return not orphan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--scenario", type=int, default=37)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--manuscript", default=None,
                    help="optional main.tex to check for undefined result macros")
    args = ap.parse_args()

    print(f"1) re-running S{args.scenario} seed{args.seed} of the main "
          f"experiment from raw CSVs")
    a = recheck_cell(args.data_root, args.scenario, args.seed)

    print("\n2) recomputing every macro in numbers.tex from the result CSVs")
    b = recheck_macros()

    tex = pathlib.Path(args.manuscript) if args.manuscript else None
    if tex and tex.exists():
        print("\n3) checking the manuscript uses no undefined result macro")
        c = check_no_orphan_macros(tex)
    else:
        print("\n3) manuscript check skipped (pass --manuscript path/to/main.tex)")
        c = True

    print("\nPASS" if (a and b and c) else "\nFAIL")
    return 0 if (a and b and c) else 1


if __name__ == "__main__":
    sys.exit(main())
