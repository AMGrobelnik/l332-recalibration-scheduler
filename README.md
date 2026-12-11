# LogiCAL: logical-error-guided qubit calibration for surface codes

Code for the L332 report "LogiCAL: Logical-Error-Guided Qubit Calibration for Surface Codes".
It simulates a distance-7 surface-code memory on a drifting superconducting chip for 24 hours
and compares methods that decide when to recalibrate and which qubits. The recalibration
itself is Snake (Klimov et al., 2024), reimplemented here, for LogiCAL and the baselines alike.

## Method

Each run starts with Snake calibration and a benchmark of every qubit, then steps through the
day in 15-minute steps. In each step the simulation runs a memory experiment of 7 QEC cycles
50,000 times in logical 0 and 50,000 times in logical +, and decodes it with PyMatching.

1. **Physical qubit drift detection.** A check flags when its result changes between QEC
   cycles; a pair is two checks that flag together. LogiCAL stores each check's and pair's flag
   rate right after the last calibration or recalibration, subtracts it from the current flag
   rate, and finds the rise in each qubit's physical error rate, x_q, that best explains the
   measured rises by weighted non-negative least squares. The weights come from simulating the
   circuit at the benchmarked physical error rates.
2. **Logical-error sensitivity and contribution.** After each calibration or recalibration,
   LogiCAL simulates 50,000 shots of each experiment and, for every gate g, compares the logical
   error rate of shots with and without an injected error at g. This gives the gate's
   sensitivity S_g. The qubit's logical-error sensitivity is
   s_q = Σ_g S_g p_g / Σ_g n_g p_g over the qubit's gates (single-qubit gates, idle periods, and
   half of each CZ). Its contribution to the logical error is d_q = x_q s_q, for data and
   measure qubits alike. LogiCAL acts on the lower bound (Eq. 2 of the report)
   ℓ_q = max(0, d_q − z σ_q √(1 + 1/n_ref)), with z = 3, σ_q the step-to-step spread of d_q
   over 36 steps of noise history and n_ref = 6 pooled reference steps.
3. **Recalibration scheduling.**
   - At a job boundary, LogiCAL first runs a **full recalibration** (Snake on the whole chip)
     if Σ_q ℓ_q is at least b times the logical error rate P_L at the last calibration or
     recalibration.
   - Otherwise, at a job boundary or in an idle window, it runs **selective recalibration**
     (Snake healing of the chosen qubits). It picks the qubits whose benefit ℓ_q·H, the logical
     error the qubit's drift adds over the horizon H, exceeds their cost, 1.004 minutes of
     recalibration latency per qubit charged at the current estimated P_L. Qubits are taken
     largest net benefit first, and only if their total net benefit also covers the 5-minute
     overhead.
   - A qubit recalibrated in the last c minutes, the cooldown, is not chosen again.
   - Selective recalibrations draw on a latency budget that refills at 102.4 minutes per day
     (one full recalibration's latency) and holds at most one day's worth.
   - H, b and c are tuned.

Each method is scored by its logical error rate per QEC cycle, (1 − (1 − 2P)^(1/7))/2 for a
memory experiment that fails with probability P, and by its recalibration latency (minutes per
day, or % of time).

### Drift scenarios, chips and tuning

- **Drift scenarios**: IBM faults, IBM faults ×3, Excursions and Fast drift (`faults.yaml`,
  `drift.yaml`; each value cites its source).
- **Chips**: every method is tuned on the tuning chips 900-909 and run once on the held-out
  chips 10-29. Each chip number seeds its
  qubits, drift, faults and shots.
- **Goals** (`make_campaign.py`, on the tuning chips): the lowest logical error rate; the lowest
  latency at a logical error rate no higher than daily full recalibration's; and
  budget-matched, the lowest logical error rate at a latency of at most 7.11% (102.4 min/day).

### Names in the code

| Code | Report |
|---|---|
| `S-vor1-2L` | Ours (LogiCAL) |
| `0` | No maintenance |
| `F` | Full recalibration once a day (or on a period) |
| `H-thr` | Snake healing, threshold trigger |
| `H-rise-thr` | Snake healing, rise trigger |
| `R-reloc` | ReloQate baseline |
| `C-insitu` | CaliQEC baseline |
| `full_bar` | b, full-recalibration bar |
| `vor_horizon_min` | H, horizon |
| `cooldown_min` | c, cooldown |
| `vor_z` | z of Eq. 2 |
| `vor_noise_steps` | steps of noise history |
| `vor_ref_steps` | n_ref |
| `pause_min` | recalibration latency |
| `ibm_taqe` | IBM faults |
| `ibm3x` | IBM faults ×3 |
| `excursion-high` | Excursions |
| `growth-fast-narrow` | Fast drift |
| `level_idle` | selective recalibration on |
| `full_gap_min` | least minutes between full ones |

`level_busy`, `iso_*`, `accept_check` and `select_seed` are switches of variants that the
report does not describe, or of its ablations; the report's Ours runs with `level_busy: false`
and `accept_check: 'off'`.

## Install

```
uv sync
```

This needs uv and Python 3.12. It installs the package `l332qt` from `src/` in editable mode,
plus pytest.

## Reproduce the tables and the figure

The report's numbers come from 33 grids in `scan.yaml`:

| Family | Chips | Content |
|---|---|---|
| `joint2` | 900-909 | Ours, Snake healing, full |
| `joint2h` | 10-29 | the same, held out |
| `fullonly` | 900-909 | Ours without selective |
| `fullonlyh` | 10-29 | the same, held out |
| `sotat2` | 900-909 | ReloQate and CaliQEC |
| `sotaf3` | 10-29 | the same, held out |
| `randb` | 10-29 | Ours with random qubits |
| `extra-*` | 900-909 | Fast drift, low latency |
| `extrah*` | 10-29 | the same, held out |

The first seven families have one grid per drift scenario (`ibm`, `ibm3x`, `excursion-high`,
`growth-fast-narrow`); `randb` has no Fast drift grid. The extra grids exist only for Fast
drift: `extra-ours`, `extra2h60-ours`, `extra2h120-ours` and `extra-snake` on the tuning chips,
and `extrah` (Snake healing, rise trigger) and `extrah2-ours` on the held-out chips.
`make_campaign.py` adds them to the joint2 pool for the budget-matched goal only; they give the
Fast drift budget-matched cells of Ours (40.2, 5.88%) and Snake healing, rise trigger (40.4,
7.43%). Some extra Ours settings use `full_gap_min`, the least number of minutes between two
full recalibrations (off by default). The picked Ours setting (b = 16, H = 60, c = 240) never
runs a full recalibration on the held-out chips, so its result is the same with the gap off.

To run one grid:

```
uv run python -m l332qt.scan joint2h-ibm --workers 16
```

It writes `results/grids/joint2h-ibm/` with `calibration.csv`, `runs.csv` (one row per run) and
`runs.jsonl` (each finished run's per-step rows). `runs.csv` is written only after every run in
the grid finishes. An interrupted grid leaves `calibration.csv` and `runs.jsonl`, and `--resume`
continues it. Logs go to `results/logs/`.

### Quick check

One run checks the setup: held-out chip 10, no maintenance.

```
uv run python -m l332qt.scan joint2h-ibm --chips 10 --conds 0 --workers 1
```

It writes `runs.csv` and `runs.jsonl` into `results/grids/joint2h-ibm/`. It costs about
7 CPU-minutes, one 24-hour run at d=7. There are no calibration runs, because arm 0 ignores
the thresholds they set. The log line ending `mean ler 2.083e-03` gives the run's mean error rate over all 97 steps.
Compare it with 0.0020829.
The section "Why a rerun differs from the stored campaign" under Checks explains the
comparison.

Compute: the per-step wall times of the 9,783 runs stored from the report's grids average
6.5 CPU-minutes per 24-hour run at d=7. Of that, 6.2 is the simulated steps and 0.2 is each
run's own starting tune of the chip (step 0, `init_factor.py`), not the separate calibration
runs.
The 27 original grids hold 29,221 runs, 81 of them calibration runs, so the campaign is about 3,100
CPU-hours; run it on a server. The six extra grids add 560 runs.

When every grid has finished:

```
uv run python scripts/make_campaign.py   # results/grids    -> results/campaign/{cells,chips,picks}.csv
uv run python scripts/make_tables.py     # results/campaign -> results/tables/table2.tex, table3.tex
uv run python scripts/make_fig2.py       # results/campaign -> results/figures/fig2-tradeoff.{png,pdf}
```

`make_campaign.py` needs every grid in `scan.yaml`, the tuning grids (`joint2-*`) included. It
stops with `no tuning grid joint2-<env>` when one is missing.

Fig. 2's intervals are percentile bootstraps over the held-out chips (10,000 resamples, seed
20261210). Every path above is under the gitignored `results/`.

The ablations: "Without full recalibration" is Ours with `full_bar: null`; "Without selective
recalibration" is the `fullonly` family; "Selective recalibration of random qubits" is Ours
with `select_seed`, which recalibrates as many random qubits at the same times.

## Layout

```
src/l332qt/
  scan.py         grids of scan.yaml -> calibration, runs, runs.csv (Experimental setup)
  stream.py       the 15-minute loop, LogiCAL and every baseline (Methods)
  online.py       loop pieces: decoding, benchmarking, latency accounting
  device.py       chip model: frequencies, T1, defects, gate errors (Table 1)
  drift.py        drift profiles of drift.yaml
  faults.py       drift scenarios of faults.yaml (IBM faults, Excursions)
  qec.py          Stim memory circuits and PyMatching decoding
  detect.py       per-qubit drift detection from flag rates
  snake.py        Snake frequency optimiser
  init_factor.py  the starting calibration of each chip
  common.py       chip sampling and error-scale calibration
  run_store.py    resumable store of finished runs
scripts/
  make_campaign.py, make_tables.py, make_fig2.py   Tables 2-3 and Fig. 2 (Results)
  check_equivalence.py                              seeded check against the generating code
tests/            pytest: grid expansion, cell names, summaries
*.yaml            settings: config (chip and Snake), online (loop defaults), drift, faults, scan
```

## Checks

```
uv run pytest                 # fast tests, under 20 s
uv run pytest -m slow         # one tiny end-to-end scan at d=3
uv run python scripts/check_equivalence.py --reference-repo <generating-code-repo>
```

`check_equivalence.py` runs one held-out chip of eleven report cells, covering every method
above, once with this code and once with the code that produced the report (its git tag `r57`,
or `r58` for ReloQate and CaliQEC), and checks that the per-step logical error rates and the
recalibration latency agree bit for bit. It runs 6 hours by default; `--hours 24` runs the full
day.

### Why a rerun differs from the stored campaign

Take no maintenance on held-out chip 10 under IBM faults. The stored campaign value is
0.0020794. A fresh 24-hour run of this code gives a higher mean, for two reasons that add up:

1. **Platform: +0.17%.** The campaign ran on Linux x86-64. The same seed on another CPU (here
   Apple arm64) gives a slightly different starting device, because floating-point results
   differ in the last bits and Stim's seeded sampling depends on the machine's SIMD width.
   - The step-0 error rate is 0.0016782 here and 0.0016709 in the campaign.
   - Averaged over all 97 steps, the fresh run gives 0.0020829 and the stored steps 0.0020794.

   Seeded reruns match exactly only on the same platform, so the equivalence check compares two
   runs made on one machine.
2. **Step 0 in reused runs: +0.20% on the stored steps.**
   - In the generating code, a run that served several settings (no maintenance, daily full
     recalibration and Snake healing) was written once per setting.
   - Its summary pooled all the copies and dropped only one step-0 row, so the stored means of
     those methods in effect include step 0, the starting calibration.
   - LogiCAL's runs are unique and were not affected.
   - `l332qt.scan` writes each run once and averages steps 1 to the end for every method. On
     the stored steps of chip 10 this moves the mean from 0.0020794 to 0.0020836.

## Credits

The code reuses these libraries:

- Stim, for circuit simulation;
- PyMatching, for minimum-weight perfect-matching decoding;
- NumPy, SciPy, Matplotlib, PyYAML and loguru.

Snake's optimiser and healing triggers are reimplemented from Klimov et al., "Optimizing
quantum gates towards the scale of logical qubits", Nature Communications 15, 2442 (2024).
The ReloQate and CaliQEC baselines follow the published descriptions of those methods.

Run outputs, and the calibration data behind the drift and fault settings, are not in this
repository. Comments in `drift.yaml` and `faults.yaml` give the source of each value: a cited
paper, a fit to published data, or ASSUMED.

## Licence

Licence: to be chosen.
