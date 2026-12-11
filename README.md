# LogiCAL: logical-error-guided qubit calibration for surface codes

Code for the L332 report "LogiCAL: Logical-Error-Guided Qubit Calibration for Surface Codes".
It simulates a distance-7 surface-code patch on a drifting, faulty superconducting chip for a
day, and compares schedulers that decide when to pause it for recalibration and which qubits
to recalibrate. LogiCAL watches the syndrome stream, raises an alarm when the estimated
logical-failure risk passes a calibrated threshold, and then recalibrates either the qubits it
blames (selective) or the whole chip (full). Each method is scored on its logical error rate
and its downtime.

## Install

```
uv sync
```

This needs uv and Python 3.12. It installs the package `l332qt` from `src/` in editable mode,
plus pytest.

## Reproduce the tables and the figure

The report's numbers come from 27 grids in `scan.yaml`. Each grid is one method family in one
environment:

| Family | Chips | Content |
|---|---|---|
| `joint2` | 900-909 | LogiCAL, Snake, full daily |
| `joint2h` | 10-29 | the same on held-out chips |
| `fullonly` | 900-909 | LogiCAL without selective |
| `fullonlyh` | 10-29 | the same on held-out chips |
| `sotat2` | 900-909 | ReloQate- and CaliQEC-style |
| `sotaf3` | 10-29 | the same on held-out chips |
| `randb` | 10-29 | LogiCAL with random qubits |

The four environments are `ibm`, `ibm3x`, `excursion-high` and `growth-fast-narrow`; `randb`
has no `growth-fast-narrow` grid. To run one grid:

```
uv run python -m l332qt.scan joint2h-ibm --workers 16
```

It writes `results/grids/joint2h-ibm/` with three things:

- `calibration.csv`: LogiCAL's alarm threshold. It is the risk that the never-firing `S-trig`
  runs on chips 900-902 exceed once a day.
- `runs.csv`: one row per run.
- `runs.jsonl`: every finished run's per-step rows, appended as it finishes.

A grid that stops can be continued with `--resume`. Logs go to `results/logs/`.

A simulated 24-hour day at the report settings (d=7, 15-minute steps, 50,000 shots per basis)
takes about 17.7 CPU-minutes. The 27 grids hold 29,221 runs, 81 of them calibration runs. At that
rate the campaign is about 8,600 CPU-hours, so run it on a server.

When every grid has finished:

```
uv run python scripts/make_campaign.py   # results/grids    -> results/campaign/{cells,chips,picks}.csv
uv run python scripts/make_tables.py     # results/campaign -> results/tables/table2.tex, table3.tex
uv run python scripts/make_fig2.py       # results/campaign -> results/figures/fig2-tradeoff.{png,pdf}
```

`make_campaign.py` picks each method's settings on the tuning chips (900-909). The three goals
are:

- lowest errors;
- lowest downtime with errors no worse than daily full recalibration;
- lowest errors within the daily full recalibration's downtime.

It then reports each pick on the held-out chips (10-29). Every path above is under the
gitignored `results/`.

### Two Fast-drift cells not yet in this release

In the Fast drift column of Tables 2 and 3, the budget-matched rows for Snake healing with the
rise trigger (40.4, 7.43%) and for LogiCAL (40.2, 5.88%) come from a later round of extra grids.
These grids are not yet in `scan.yaml`, so `make_tables.py` prints `--` in those two cells:

- tuning grids `extra-ours`, `extra-snake`, `extra2h60-ours` and `extra2h120-ours` on
  `growth-fast-narrow`;
- held-out grids `extrah` and `extrah2-ours`.

The LogiCAL pick also needs one more stream option, `full_gap_min`, which sets the least number
of minutes between two whole-chip recalibrations (off by default). Every other cell, and Fig. 2
apart from those two points, comes from the 27 grids above.

## Methods and where they live

| Method in the report | Arm | Grid family |
|---|---|---|
| No maintenance | `0` | `joint2h` |
| Full recalibration once a day | `F` | `joint2h` |
| Snake healing, threshold trigger | `H-thr` | `joint2h` |
| Snake healing, rise trigger | `H-rise-thr` | `joint2h` |
| LogiCAL (ours) | `S-vor1-2L` | `joint2h` |
| Without full recalibration | `S-vor1-2L` | `joint2h` |
| Without selective recalibration | `S-vor1-2L` | `fullonlyh` |
| Random qubits | `S-vor1-2L` | `randb` |
| ReloQate-style relocation | `R-reloc` | `sotaf3` |
| CaliQEC-style in-situ | `C-insitu` | `sotaf3` |

"Without full recalibration" is LogiCAL with `full_bar: null`, so it never takes the
whole-chip path. "Random qubits" is LogiCAL with `select_seed`, which recalibrates as many
random qubits as LogiCAL would have chosen.

## Layout

```
src/l332qt/
  scan.py         grids of scan.yaml -> calibration, runs, runs.csv (Experimental setup)
  stream.py       the 15-minute loop and every arm, LogiCAL included (Approach)
  online.py       shared loop pieces: decoding, benchmarking, pause accounting
  device.py       chip model: frequencies, T1, TLS defects, gate errors (Table 1)
  drift.py        drift profiles of drift.yaml
  faults.py       fault scenarios of faults.yaml (IBM faults, excursions)
  qec.py          Stim memory circuits and PyMatching decoding
  detect.py       per-qubit error attribution from syndromes
  snake.py        Snake frequency optimiser
  init_factor.py  the starting tune of each chip
  common.py       chip sampling and error-scale calibration
  run_store.py    resumable store of finished runs
scripts/
  make_campaign.py, make_tables.py, make_fig2.py   Tables 2-3 and Fig. 2 (Results)
  check_equivalence.py                              seeded check against the generating code
tests/            pytest: grid expansion, cell names, threshold, summaries
*.yaml            settings: config (chip and Snake), online (loop defaults), drift, faults, scan
```

## Checks

```
uv run pytest                 # fast tests, a few seconds
uv run pytest -m slow         # one tiny end-to-end scan at d=3
uv run python scripts/check_equivalence.py --reference-repo <generating-code-repo>
```

`check_equivalence.py` runs one held-out chip of eleven report cells. It covers every arm above
and both LogiCAL threshold regimes. It runs each cell twice: once with this code and once with
the code that produced the report, exported from its git tag (`r57`, or `r58` for the
ReloQate- and CaliQEC-style arms). It then checks that the per-step logical error rates and
the downtime agree bit for bit. The check runs 6 hours by default; `--hours 24` runs the full
day.

### Why a rerun differs from the stored campaign

Take no maintenance on held-out chip 10 under IBM faults. The stored campaign value is
0.0020794. A fresh 24-hour run of this code gives a higher mean, for two reasons that add up:

1. **Platform: +0.17%.** The campaign ran on Linux x86-64. The same seed on another CPU (here
   Apple arm64) gives a slightly different starting device, because floating-point results
   differ in the last bits and Stim's seeded sampling depends on the machine's SIMD width.
   - The step-0 error rate is 0.0016782 here and 0.0016709 in the campaign.
   - Averaged over all 97 steps, the fresh run gives 0.0020829 and the stored steps 0.0020794.

   Seeded reruns match exactly only on the same platform. That is why the equivalence check
   compares two runs made on one machine.
2. **Step 0 in shared runs: +0.20% on the stored steps.**
   - In the generating code, a run that serves many configurations was written once per
     configuration. This covers no maintenance, daily full recalibration and Snake.
   - Its summary pooled all the copies and dropped only one step-0 row, so the stored means of
     those arms in effect include step 0, the shared starting tune.
   - LogiCAL's runs are unique and were not affected.
   - `l332qt.scan` writes each run once and averages steps 1 to the end for every arm. On the
     stored steps of chip 10 this moves the mean from 0.0020794 to 0.0020836.

## Credits

The code reuses these libraries:

- Stim, for circuit simulation;
- PyMatching, for minimum-weight perfect-matching decoding;
- NumPy, SciPy, Matplotlib, PyYAML and loguru.

Snake's optimiser and healing triggers are reimplemented from Klimov et al., "Optimizing
quantum gates towards the scale of logical qubits", Nature Communications 15, 2442 (2024).
The ReloQate- and CaliQEC-style arms follow the published descriptions of those methods.

Run outputs, and the calibration data behind the drift and fault settings, are not in this
repository. Comments in `drift.yaml` and `faults.yaml` give the source of each value: a cited
paper, a fit to published data, or ASSUMED.

## Licence

Licence: to be chosen.
