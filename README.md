# Persistence-referenced evaluation and confidence-adaptive probing for mmWave V2V beam prediction

Code for the manuscript *"When Is Sensing Worth It? Persistence-Referenced
Evaluation and Confidence-Adaptive Beam Probing for mmWave V2V Links"*
(M. Uko and M. A. Umoren, under review).

Every number, table, and figure in the paper is produced by these scripts from
the public **DeepSense 6G** V2V measurements, scenarios 36 to 39. The paper asks
how much a learned beam predictor adds over **persistence** (keeping the current
beam), across prediction horizons, under a split by driving sequence, and per
scenario; and whether the predictor's calibrated confidence can decide how many
beams a receiver should measure.

## Data

The dataset is **not** redistributed here. Download scenarios 36, 37, 38, and 39
from the DeepSense 6G website (https://www.deepsense6g.net) under its own terms
of use, and put the four index files in one folder:

```
data/
  scenario36.csv
  scenario37.csv
  scenario38.csv
  scenario39.csv
```

Only these index files are used (GPS, per-face strongest/weakest beam power, and
beam indices). The image, radar, and LiDAR payloads are not needed.

## Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

All experiments run on a CPU. Neural models are made deterministic by seeding
before network construction and running single-threaded.

## Reproduce

```bash
python audit_data.py     --data-root data   # dataset facts, label-factorisation check -> results/audit.json
python test_causality.py --data-root data   # features must not use any sample after t
python run_all.py        --data-root data   # main table, horizon sweep, held-out scenario, split leakage
python run_extra.py      --data-root data   # feature ablation, McNemar per scenario, speed/distance strata
python check_gru.py      --data-root data   # GRU convergence check
python select_gru.py     --data-root data   # GRU settings chosen on validation data only
python run_gru.py        --data-root data   # GRU baseline under the same protocol (~2 h)
python recheck_gru.py    --data-root data   # paired GRU margins and tuning effect
python run_more.py       --data-root data   # learning curve, window length, calibration, adaptive probing
python measure_complexity.py --data-root data  # model size and CPU latency (use an idle machine)
python verify_repro.py   --data-root data   # re-derive one scenario/seed and diff against stored results
python test_bounds.py                       # rate bounds valid and tight on synthetic power vectors
python make_protocol_fig.py                 # protocol diagram
python make_tables.py                       # LaTeX tables, figures, numbers.tex, claims_check.txt
```

`results/` already holds the outputs used in the paper, so `make_tables.py` can be
run on its own to regenerate the tables and figures.

## What is checked

- **Causality.** `test_causality.py` replaces every raw sample after a cut point
  with random values and requires every feature window ending before the cut to
  be bit-identical. A truncation test would not catch a centred smoothing window;
  this one did, during development.
- **Reproducibility.** `verify_repro.py` reruns one (scenario, seed) cell from the
  raw data and compares every metric with `results/`.
- **Claims.** `make_tables.py` writes `results/claims_check.txt`, which tests each
  qualitative statement in the paper against the data.
- **Rate bounds.** `test_bounds.py` checks on synthetic power vectors that the
  achievable-rate bounds always contain the truth and that both ends are reached.

## Layout

| Path | Contents |
|---|---|
| `src/data.py` | Loading, causal feature windows, splits by driving sequence |
| `src/models.py` | Persistence, Markov, direction lookup, kNN, random forests, MLPs, GRU |
| `src/phy.py` | SNR, rate and outage bounds under partial per-face power reports |
| `src/registry.py` | Model roles and types used to select models without naming them |
| `results/` | Result CSVs, tables, figures, and `numbers.tex` used in the paper |

## Licence

Code: MIT (see `LICENSE`). The DeepSense 6G data is subject to its own licence.
