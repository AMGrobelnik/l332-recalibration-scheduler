"""The day-long recalibration loop: one chip, one arm, one step every `step_min` minutes.

The device drifts in steps of `step_min` minutes (`l332qt.drift`) with the faults of faults.yaml
written into the trace (`l332qt.faults`). Every step the in-service logical error rate (LER) of
the running memory experiment is measured on the shot seed of (chip, distance, step), which every
arm shares, so the arms of a chip are paired.

The report's arms (`run_stream`):

| Arm | Method | Reaction |
|---|---|---|
| `0` | no maintenance | none |
| `F` | full recalibration | Snake on all N qubits every period |
| `H-thr` | Snake healing, threshold | benchmark all, retune outliers |
| `H-rise-thr` | Snake healing, rise | benchmark all, retune risers |
| `S-vor1-2L` | LogiCAL | value of repair, idle or full |
| `S-trig` | LogiCAL's calibration | never fires; records the risk |
| `R-reloc` | ReloQate-style | relocate when the event rate rises (*) |
| `C-insitu` | CaliQEC-style | retune each qubit in turn in place |

(*) R-reloc moves the logical qubit, modelled as F's whole-chip retune, when the step's
detection-event rate over the rate right after the last move reaches `reloc_threshold` (at most
once every `RELOC_LOCKOUT_STEPS` steps).

A healer benchmarks every qubit each period. It retunes each qubit whose error exceeds
`heal_threshold` times the chip median (H-thr), or whose rise since the last benchmark exceeds
`heal_threshold` times that benchmark's median (H-rise-thr). It pays N measured plus one tuned
per retuned qubit.

LogiCAL (`S-vor1-2L`) reads only syndromes. The detector statistics of the step's batch, against
those at the last accepted calibration, give each qubit's rise in gate faults per experiment,
x_q (`detect.score_qubits`). The logical damage of qubit q is x_q s_q, with s_q its gates'
sensitivity of the logical failure probability (`cal_state`). The alarm is the relative rise
sum_q x_q s_q / P_L(cal) against the calibrated threshold.

On an alarm, retuning q is worth its damage less `vor_z` noise units (`noise_scale`), held for
`vor_horizon_min`, against its pause at the current failure rate (`repair_value`). The arm then
acts at one of three levels under a program schedule (`Schedule`):

1. **Full.** It recalibrates the whole chip at a program boundary when the combined damage passes
   `full_bar` (`full_fire`).
2. **Idle.** Otherwise it retunes the qubits worth their pause in an idle window (`vor_select`).
3. **Busy.** With `level_busy`, a damaged qubit found while a job runs is cut out of the running
   code and retuned without a pause, its logical error charged on the steps it is out
   (`iso_select`, `iso_factor`); the report's appendix on qubit isolation.

`select_seed` swaps the chosen qubits for as many random ones (the random-qubits ablation).
`accept_check: off` keeps every repair (no verification).

Time. Step t covers minutes [t s, (t + 1) s). Its batch is measured at the start. A reaction
decided on it starts its pause at the end of the step, so the next `ceil(pause / s)` steps are out
of service. A partly paused step counts by its in-service fraction (column `in_service`). The new
frequencies apply from the end of the pause. Every step is measured even when paused, but only
in-service steps count for the LER average and only their syndromes reach an alarm. After a
reaction no new alarm is raised for `cooldown_min` minutes after the pause ends.

Every reaction adds `reaction_overhead_min` to its pause. `budget` (full recalibrations per day)
gives every arm a pause bucket that refills at that rate; a reaction goes ahead only if the bucket
holds its pause.

The isolation options `iso_max`, `iso_combine` and `iso_rota_min` (several qubits out at once, a
fixed rota) stay at their defaults in every grid of scan.yaml.
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass, replace

import numpy as np
from l332qt import common as C
from l332qt import device as D
from l332qt import drift as R
from l332qt import faults as FI
from l332qt import init_factor as IF
from l332qt import online as O
from l332qt import qec
from l332qt.snake import Problem
from loguru import logger

TRIGGERED = {  # arm -> the arm whose pause it pays
    "S-trig": "S",  # the top-k damaged qubits once the risk passes the threshold
    "S-vor1": "S",  # value of repair: the qubits worth their pause, on the first step worth it
}
THRESH_HEAL = ("H-thr", "H-rise-thr")  # periodic healers retuning every qubit past `heal_threshold`
PERIODIC = ("F", *THRESH_HEAL)
# `select_seed` (an integer; None: the chosen qubits) makes S-vor1-2L act on a uniformly random
# set of the same size, drawn from the qubits
# its own rule leaves eligible (not held by a cooldown, not already out), at every idle repair and
# every isolation; the chip, drift, estimator, triggers, budget, pauses and accept check are the
# targeted arm's, the draw has its own stream (`select_rng`). `tune_seed` (0: every run so far)
# reseeds Snake alone: the starting tune's generators (`init_factor`) and every retune's
# (`online.EpochContext.gen`); the chip, drift and shot seeds do not move. Neither is in DEFAULTS,
# so no old run key changes (`scan.signature` drops them at their defaults).
# `accept_check` ("on": the keep-or-undo decision of the accept check; "off": every repair that
# moves a frequency is kept, the check batch still measured and its pause still charged, so only the
# decision differs; ours only) is the verification ablation.
CONTROL_DEFAULTS = {"select_seed": None, "tune_seed": 0, "accept_check": "on"}
_SELECT_TAG = 9209  # seed entry of the random qubit selection
# S-vor1-2L (LogiCAL) picks the level of each reaction from the qubit's situation under a
# program schedule (`Schedule`). Levels, checked in this order on
# every in-service step: (1) whole chip at a program boundary when the combined damage passes
# `full_bar` (`full_fire`; full Snake, outside the bucket, then a new syndrome reference); (2) idle
# patch: S-vor1 exactly, at an idle-window start or a boundary; (3) qubit in use: one qubit cut out
# of the running code (`iso_select`), no pause, its logical error charged on the steps the repair
# overlaps (`iso_factor`). Switches `level_idle`, `level_busy` and `full_bar` turn each on alone.
TWO_LEVEL = {"S-vor1-2L": "S-vor1"}  # arm -> its rule
TRIGGERED = {**TRIGGERED, "S-vor1-2L": "S"}
_SCHED_TAG = 9307  # seed entry of a chip's schedule phases
ARMS = ("0", *PERIODIC, *TRIGGERED)
RISE = frozenset({"H-rise-thr"})  # ranked by rise since last benchmark
SYNDROME_ALARM = frozenset(
    {"S-trig", "S-vor1", "S-vor1-2L"}
)
VALUE_ARMS = frozenset({"S-vor1", "S-vor1-2L"})  # value-of-repair trigger
# Every arm decodes each step on the true current noise (`online.measure`).
_PHASE_TAG = 9101  # seed entry of the periodic phase of a chip
_CHECK_SEED = 500_000_009  # offset of the independent accept-check seed
EXTRA_COLUMNS = (
    "cell",
    "meas_min_per_qubit",
    "bucket_min",
    "refused",
    "step_min",
    "minute",
    "in_service",
    "risk",
    "alarm",
    "setting",
    "fault_ref",
    "faults",
    "fault_rate_scale",
    "cooldown_min",
    "tuning",
)
NEW_COLUMNS = ("vor_live",)  # S-vor: qubits whose repair value exceeds its cost
FAIR_COLUMNS = ("reaction_overhead_min", "heal_threshold")  # fair baselines (not of old CSVs)
# Row columns of S-vor1-2L: the level of a reaction (1 whole chip, 2 idle patch, 3 qubit in
# use), the minutes an isolation
# overlaps the step and its multiplier, whether the reaction start (end of the step) is an
# allowed local start or a program boundary, the combined damage over P_L(cal), and the minutes a
# reaction waited for the schedule
TWO_LEVEL_COLUMNS = ("level", "iso_min", "iso_x", "sched_local", "sched_boundary", "full_risk",
                     "sched_wait_min", "retunes", "retunes_per_day")  # retunes: qubits, cumulative
# Whether a step's per-round error reached 0.5 (the logical qubit randomised); its `ler` is then
# capped at 0.5 (qec.per_round)
SAT_COLUMNS = ("ler_saturated",)
SOTA_COLUMNS = ("n_reloc", "reloc_signal", "insitu_qubits")  # written only by the two arms above
COLUMNS = (*O.COLUMNS, *EXTRA_COLUMNS, *NEW_COLUMNS, *FAIR_COLUMNS, *IF.COLUMNS,
           *TWO_LEVEL_COLUMNS, *SAT_COLUMNS, *SOTA_COLUMNS)
DEFAULTS = {
    "step_min": 60,
    "periods_min": [360],
    "thresholds": [0.05],
    "cooldown_min": 60,
    "window_steps": 1,
    "reference": "arm",
    "budget": None,
    "bucket_cap": 1.0,
    "phase": "zero",
    "accept_seed": "same",
    "cooldown_pass": "off",
    # value of repair (S-vor); reasons in online.yaml
    "vor_horizon_min": 240.0,
    "vor_pause_weight": 1.0,
    "vor_z": 3.0,
    "vor_noise_steps": 36,
    "vor_noise_min": 6,
    "vor_ref_steps": 6,
    "vor_k_max": None,
}
PASS_ARMS = frozenset({"S-trig"})  # selection known before the pause
# keys of grids that do not set them stay as they were: `reaction_overhead_min` is a fixed pause
# added to every reaction of every arm; `heal_threshold` is the outlier threshold of THRESH_HEAL.
FAIR_DEFAULTS = {"reaction_overhead_min": 0.0, "heal_threshold": None}
# `boundary_every_min`, an idle window of `idle_len_min` every `idle_every_min` (0: none); None:
# no schedule, every step allowed (as before). S-vor1-2L's switches: `level_idle` (S-vor1's rule
# at idle starts and boundaries), `level_busy` (one qubit cut out of the running code),
# `full_bar` (whole-chip retune at a boundary; None: off). The isolation multipliers
# `iso_mult_data` and `iso_mult_anc` have no default here: the grid sets them in scan.yaml (one
# place). `iso_cost_weight` scales the isolation cost (0: the cost test is bypassed, a control).
# `iso_rota_min` (None: off) replaces the busy rule by a fixed rota, the stand-in for the
# qubits 0, 1, ..., N - 1, 0, ... are cut out and retuned in turn, the k-th due at minute
# k `iso_rota_min` / N (every qubit once per `iso_rota_min`), one at a time, at busy steps only
# (as the busy level: never at an idle start or a boundary, so without a schedule it never runs;
# a qubit due there waits for the next busy step), with no damage estimate and no cost test,
# charged the same isolation multiplier.
SCHED_DEFAULTS = {"idle_every_min": None, "idle_len_min": 0, "boundary_every_min": None}
# `full_gap_min` (None: off) spaces the full recalibrations: one does not start within that many
# minutes of the start of the previous one (the first is never held back). Off, a run keeps its key.
TWO_LEVEL_DEFAULTS = {"level_idle": True, "level_busy": True, "full_bar": None,
                      "full_gap_min": None, "iso_mult_data": None, "iso_mult_anc": None, "iso_cost_weight": 1.0,
                      "iso_rota_min": None}
# Several isolations (not in the report): with `iso_max` above 1, more than one qubit
# the busy level may have cut out at the same time: at a busy step it adds qubits greedily
# (`iso_select`) while fewer than `iso_max` are out, each passing the rule with its marginal
# cost, the combined multiplier with it minus without it. Every qubit is out for one repair time
# from its start (several chosen at one step are repaired in parallel); the idle and whole-chip
# levels still wait until the last is back. `iso_combine` is the multiplier of a set out together
# (`iso_combined`): `product` of the single multipliers (ASSUMED), or `worst-pair` from the
# measured pair factors `iso_pair_dd`, `iso_pair_da` and `iso_pair_aa` (the worst pair of each kind). Unset or 1, a run keeps its key (`scan.signature`).
ISO_MULTI_DEFAULTS = {"iso_max": 1, "iso_combine": "product", "iso_pair_dd": None,
                      "iso_pair_da": None, "iso_pair_aa": None}
TWO_LEVEL_DEFAULTS = {**TWO_LEVEL_DEFAULTS, **ISO_MULTI_DEFAULTS}
ISO_COMBINES = ("product", "worst-pair")
ISO_PAIR_KEYS = {"dd": "iso_pair_dd", "da": "iso_pair_da", "aa": "iso_pair_aa"}

# Idealised reference arms of the state-of-the-art comparison. Both charge no pause, apply every
# action they propose and read no true error rate.
#   R-reloc: relocates the patch (F's whole-chip recalibration) once the detection-event rate over
#   its reference batch reaches `reloc_threshold`; a move waits RELOC_LOCKOUT_STEPS steps.
#   C-insitu: retunes on a fixed schedule, every qubit once per `insitu_period` minutes.
RELOC = {"R-reloc": "R-reloc"}
INSITU = {"C-insitu": "C-insitu"}
SOTA_ARMS = ("R-reloc", "C-insitu")
RELOC_LOCKOUT_STEPS = 7
SOTA_DEFAULTS = {"reloc_threshold": None, "insitu_period": None}
ARMS = (*ARMS, *SOTA_ARMS)


def _check_schedule(st: dict) -> None:
    step = int(st["step_min"])
    for key in SCHED_DEFAULTS:
        v = st[key]
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or v % step:
            raise ValueError(f"stream.{key} must be a non-negative multiple of step_min {step}, "
                             f"not {v!r}")
    for key in ("idle_every_min", "boundary_every_min"):
        if st[key] is not None and st[key] <= 0:
            raise ValueError(f"stream.{key} must be positive or null, not {st[key]!r}")
    if st["idle_len_min"] is None or (st["idle_every_min"] is not None
                                      and st["idle_len_min"] >= st["idle_every_min"]):
        raise ValueError("stream.idle_len_min must be below idle_every_min")
    for key in ("level_idle", "level_busy"):
        if not isinstance(st[key], bool):
            raise ValueError(f"stream.{key} must be true or false, not {st[key]!r}")
    if st["full_bar"] is not None and float(st["full_bar"]) < 0:
        raise ValueError("stream.full_bar must be non-negative or null")
    gap = st["full_gap_min"]
    if gap is not None and (isinstance(gap, bool) or not isinstance(gap, (int, float))
                            or float(gap) < int(st["step_min"])):
        raise ValueError(f"stream.full_gap_min must be null or at least step_min, not {gap!r}")
    for key in ("iso_mult_data", "iso_mult_anc"):
        if st[key] is not None and float(st[key]) < 1.0:
            raise ValueError(f"stream.{key} must be at least 1, not {st[key]!r}")
    if float(st["iso_cost_weight"]) < 0:
        raise ValueError("stream.iso_cost_weight must not be negative")
    if st["iso_rota_min"] is not None and float(st["iso_rota_min"]) <= 0:
        raise ValueError("stream.iso_rota_min must be positive or null")
    k = st["iso_max"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"stream.iso_max must be a positive integer, not {k!r}")
    if st["iso_combine"] not in ISO_COMBINES:
        raise ValueError(f"stream.iso_combine must be one of {ISO_COMBINES}, "
                         f"not {st['iso_combine']!r}")
    for key in ISO_PAIR_KEYS.values():
        if st[key] is not None and float(st[key]) < 1.0:
            raise ValueError(f"stream.{key} must be at least 1 or null, not {st[key]!r}")
    if k > 1 and st["iso_combine"] == "worst-pair" and any(
            st[key] is None for key in ISO_PAIR_KEYS.values()):
        raise ValueError("stream.iso_combine worst-pair needs iso_pair_dd, iso_pair_da and "
                         "iso_pair_aa")


def settings(cfg: dict) -> dict:
    """The `stream` block of the config with its defaults."""
    st = {**DEFAULTS, **FAIR_DEFAULTS, **SCHED_DEFAULTS, **TWO_LEVEL_DEFAULTS, **CONTROL_DEFAULTS,
          **SOTA_DEFAULTS, **(cfg.get("stream") or {})}
    _check_schedule(st)
    sel = st["select_seed"]
    if sel is not None and (isinstance(sel, bool) or not isinstance(sel, int) or sel < 0):
        raise ValueError(f"stream.select_seed must be null or an integer >= 0, not {sel!r}")
    if st["accept_check"] not in ("on", "off"):
        raise ValueError(f"stream.accept_check must be on or off, not {st['accept_check']!r}")
    if float(st["reaction_overhead_min"]) < 0:
        raise ValueError("stream.reaction_overhead_min must not be negative")
    for key in ("reloc_threshold", "insitu_period"):
        v = st[key]
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0):
            raise ValueError(f"stream.{key} must be null or a positive number, not {v!r}")
    for key, ok in (
        ("phase", ("zero", "random")),
        ("accept_seed", ("same", "independent")),
        ("cooldown_pass", ("off", "disjoint")),
    ):
        if st[key] not in ok:
            raise ValueError(f"stream.{key} must be one of {ok}, not {st[key]!r}")
    IF.init_options(st)  # `init` (see `init_factor.INITS`) and `init_seeds`, not in DEFAULTS
    return st


def rule_of(cond: str) -> str:
    """The maintenance rule of an arm: S-vor1-2L is S-vor1's rule with its levels (`TWO_LEVEL`)."""
    return TWO_LEVEL.get(cond, cond)


def base_arm(cond: str) -> str:
    """The arm whose pause cost a condition pays (a triggered arm pays its reaction's)."""
    cond = rule_of(cond)
    if cond in THRESH_HEAL:
        return "H"
    return TRIGGERED.get(cond, cond)


def reaction_cost(cond: str, n: int, k: int, cfg: dict) -> O.ReactionCost:
    return O.reaction_cost(base_arm(cond), n, k, cfg)


def heal_select(level: np.ndarray, prev: np.ndarray | None, threshold: float) -> tuple[int, ...]:
    """The qubits a threshold healer retunes, worst first: every qubit whose benchmarked error
    `level` exceeds `threshold` times the chip median (H-thr), or with `prev` (its level at the
    last benchmark) whose rise exceeds `threshold` times the median of `prev` (H-rise-thr)."""
    if prev is None:
        score = np.asarray(level, float) / max(float(np.median(level)), 1e-300)
    else:
        score = (np.asarray(level, float) - prev) / max(float(np.median(prev)), 1e-300)
    order = np.argsort(-score, kind="stable")
    return tuple(int(q) for q in order if score[q] > float(threshold))


def select_rng(chip: int, d: int, step: int, select_seed: int, *,
               drift_seed: int) -> np.random.Generator:
    """The random stream of `select_seed`'s qubit choice at one step: the run's seeds (drift seed,
    chip, distance, step) and the select seed, apart from every other stream."""
    return np.random.default_rng([drift_seed, chip, d, step, select_seed, _SELECT_TAG])


def random_like(chosen: tuple[int, ...], eligible: list[int],
                rng: np.random.Generator) -> tuple[int, ...]:
    """`len(chosen)` distinct qubits drawn uniformly from `eligible` (ascending); fewer if fewer
    are eligible."""
    n = min(len(chosen), len(eligible))
    return tuple(sorted(int(q) for q in rng.choice(eligible, size=n, replace=False)))


def vor_worth(value: np.ndarray, cost: np.ndarray, chosen: tuple[int, ...], *,
              overhead_cost: float) -> bool:
    """Whether a value-of-repair reaction on `chosen` pays its fixed overhead: the summed net value
    (value minus per-qubit cost) of the qubits it retunes beats `overhead_cost`."""
    return bool(chosen) and float(sum(value[q] - cost[q] for q in chosen)) > overhead_cost


class Bucket:
    """Pause tokens in minutes: refill at `budget` full retunes per day up to `cap_days` days'
    worth, never less than one reaction (`min_cap`), starting full. No budget: unlimited."""

    def __init__(
        self, budget: float | None, n: int, cfg: dict, cap_days: float, *, min_cap: float
    ) -> None:
        full = O.full_retune_minutes(n, cfg)
        self.rate = None if budget is None else float(budget) * full / 1440.0
        self.cap = (
            math.inf if budget is None else max(float(cap_days) * 1440.0 * self.rate, min_cap)
        )
        self.level = self.cap
        self.minute = 0.0

    def at(self, minute: float) -> float:
        if self.rate is not None:
            self.level = min(self.cap, self.level + (minute - self.minute) * self.rate)
        self.minute = minute
        return self.level

    def pay(self, minutes: float) -> None:
        self.level -= minutes


# --- trace with faults ---------------------------------------------------------------------


@dataclass
class Setup:
    trace: R.DriftTrace
    faults: list[FI.Fault]
    params: R.DriftParams
    scenario: str


def build_trace(
    chip: int,
    d: int,
    rate_scale: float,
    cfg: dict,
    *,
    scales: dict,
    fault_ref: bool = False,
) -> Setup:
    """The drift trace of (chip, d, rate_scale) at the stream step with the config's faults
    (`faults`: a scenario name of faults.yaml, or none) written in; `fault_ref` zeroes them."""
    st = settings(cfg)
    lay = C.layout(d)
    params = replace(
        R.load_params(rate_scale=rate_scale, profile=cfg.get("drift_profile")),
        hours=int(cfg["hours"]),
        step_minutes=int(st["step_min"]),
    )
    spec = FI.scenario(cfg.get("faults"))
    flist = FI.realise(
        spec,
        chip=chip,
        d=d,
        params=params,
        lay=lay,
        rate_scale=float(cfg.get("fault_rate_scale", 1.0)),
    )
    gen_params, gates = FI.profile_gates(flist, params, null=fault_ref)
    trace = R.generate_trace(
        C.chip_for(chip, d),
        chip,
        int(cfg["drift_seed"]),
        gen_params,
        layout=lay,
        gates=gates,
    )
    if flist:
        idx = IF.init_state(cfg, chip, d, scales).idx
        prob0 = Problem(lay, R.device_at(trace, 0), scales)
        trace = FI.apply(
            trace,
            flist,
            lay,
            idle_ghz=prob0.freqs(idx)[: lay.N],
            cz_error=prob0.split(prob0.gate_errors(idx))[1],
            seed=int(spec["seed"]) * 1_000_003 + 7_919 * chip + d,
            null=fault_ref,
        )
    return Setup(trace, flist, params, spec["name"])


# --- the alarm ------------------------------------------------------------------------------


@dataclass
class CalState:
    """What is known at the last accepted calibration (no drifted-device values)."""

    idx: np.ndarray
    p_cal: np.ndarray
    sens_q: np.ndarray  # (N,) first-order logical failure per unit of gate faults on q
    S_g: np.ndarray  # (G,) calibration-time sensitivities
    p_fail: float  # calibration-time logical failure per experiment
    weights: np.ndarray  # Snake cost weights S_g / uses at the calibration


def cal_state(
    prob: Problem, idx: np.ndarray, p_cal: np.ndarray, *, shots: int, seed: int
) -> CalState:
    """Sensitivities of the calibration-time noise model (gate errors `p_cal`, nominal readout);
    `prob` supplies only the layout and gate counts, never its drifted errors."""
    att = qec.attribute(prob, idx, shots, seed, gate_errors=p_cal, p_meas=D.P_MEAS)
    num = O.per_qubit(prob, att.S_g * p_cal)
    den = O.per_qubit(prob, prob.gate_count * p_cal)
    sens = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    w = qec.attribution_weights(prob, idx, att, gate_errors=p_cal)
    return CalState(idx.copy(), p_cal.copy(), sens, att.S_g, max(att.p_fail, 1e-12), w)


def syndrome_damage(
    prob: Problem,
    cal: CalState,
    now: list,
    ref: list,
    *,
    detect,
    method: str | None,
) -> np.ndarray:
    """Per-qubit logical damage x_q s_q from detector statistics (one per basis) now and at the
    calibration; reads the circuit at the calibration, never the drifted device's errors."""
    circuits = qec.circuits_for(prob, cal.idx, cal.p_cal, p_meas=D.P_MEAS)
    extra = {} if method is None else {"method": method}
    x = detect.score_qubits(
        circuit=[circuits[b][0] for b in D.BASES],
        chip=prob.lay,
        now=now,
        ref=ref,
        **extra,
    )
    return np.maximum(np.asarray(x, float), 0.0) * cal.sens_q


def fire_rate(events: O.Events) -> float:
    """Detection events per detector and shot of one batch, both memory bases pooled: the only
    input of R-reloc's trigger (no error rate of the device is read)."""
    fired = sum(int(np.count_nonzero(events[b])) for b in D.BASES)
    size = sum(int(events[b].size) for b in D.BASES)
    return fired / size if size else math.nan


# --- value of repair (S-vor) ---------------------------------------------------------------


def noise_scale(history: list[np.ndarray], *, window: int, minimum: int) -> np.ndarray | None:
    """Per-qubit noise of the single-step damage: 1.4826 median |first difference| / sqrt 2 over
    the last `window` in-service steps. A level step (a fault, a new reference) moves one
    difference, which the median ignores. None until `minimum` differences exist."""
    h = np.asarray(history[-(window + 1) :], float)
    if len(h) - 1 < max(1, int(minimum)):
        return None
    return 1.4826 * np.median(np.abs(np.diff(h, axis=0)), axis=0) / math.sqrt(2.0)


def repair_value(
    dmg: np.ndarray,
    sigma: np.ndarray,
    *,
    n_ref: int,
    st: dict,
    p_now: float,
    pause_q_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(value, cost) per qubit of retuning it now, in logical failures per experiment times
    minutes. Value: the damage's lower bound `vor_z` noise units below the estimate (the noise of
    `now - ref` with `n_ref` batches pooled in the reference) held for `vor_horizon_min`. Cost:
    its pause `pause_q_min` charged as `vor_pause_weight` minutes of service at the estimated
    current failure rate `p_now` (the accounting of the downtime-charged LER)."""
    value = damage_lower_bound(dmg, sigma, n_ref=n_ref, z=float(st["vor_z"]))
    value = value * float(st["vor_horizon_min"])
    cost = np.full(dmg.shape, float(st["vor_pause_weight"]) * p_now * pause_q_min)
    return value, cost


def damage_lower_bound(dmg: np.ndarray, sigma: np.ndarray, *, n_ref: int, z: float) -> np.ndarray:
    """lb_q = max(dmg_q - z sigma_q sqrt(1 + 1/n_ref), 0): each qubit's damage `z` noise units
    below the estimate (the value side of `repair_value` per minute of horizon)."""
    spread = z * sigma * math.sqrt(1.0 + 1.0 / max(int(n_ref), 1))
    return np.maximum(dmg - spread, 0.0)


@dataclass(frozen=True)
class Schedule:
    """When a reaction may start (minutes of the day). An idle window starts every `idle_every`
    minutes from `phase_idle` (None: no idle windows), a program boundary every `boundary_every`
    minutes from `phase_bound` (None: none). A boundary also allows a local repair."""

    idle_every: int | None
    boundary_every: int | None
    phase_idle: int
    phase_bound: int

    def boundary_ok(self, s: float) -> bool:
        return self.boundary_every is not None and (int(s) - self.phase_bound) % self.boundary_every == 0

    def idle_ok(self, s: float) -> bool:
        return self.idle_every is not None and (int(s) - self.phase_idle) % self.idle_every == 0

    def local_ok(self, s: float) -> bool:
        """An idle-window start or a program boundary: a local (one-patch) repair may start."""
        return self.idle_ok(s) or self.boundary_ok(s)

    def wait_min(self, s: float, end: float, step: int) -> float | None:
        """Minutes from `s` to the next local start after it, before `end` (None: none left)."""
        m = int(s) + int(step)
        while m < end:
            if self.local_ok(m):
                return float(m - int(s))
            m += int(step)
        return None


def schedule_of(st: dict, chip: int, d: int) -> Schedule | None:
    """The chip's schedule (None: no schedule keys, every step allowed). Phases are seeded per
    (chip, distance), the same for every arm of a chip, as multiples of the step."""
    idle, bound = st["idle_every_min"], st["boundary_every_min"]
    if idle is None and bound is None:
        return None
    step = int(st["step_min"])
    u = np.random.default_rng([chip, d, _SCHED_TAG]).random(2)

    def phase(period: int | None, x: float) -> int:
        return 0 if period is None else int(x * period // step) * step

    idle_every = int(idle) if idle is not None and int(st["idle_len_min"]) > 0 else None
    bound_every = None if bound is None else int(bound)
    return Schedule(idle_every, bound_every, phase(idle_every, float(u[0])),
                    phase(bound_every, float(u[1])))


def whole_chip(cond: str) -> bool:
    """An arm that retunes the whole chip (F, RS): it may start only at a boundary."""
    return base_arm(cond) in O.TUNE_ALL


def iso_combined(qs: tuple[int, ...], is_data: np.ndarray, *, mult_data: float,
                 mult_anc: float, combine: str = "product",
                 pair: dict[str, float] | None = None) -> float:
    """    `product`: the product of their single multipliers X_q. `worst-pair` (`pair`: the worst
    measured factor of each kind, keys dd, da, aa): one qubit its X_q, two the pair factor of
    their kind; more are split into pairs (one left single when their number is odd) and the
    pair factors (and that single's X_q) multiplied, taking the split with the largest result
    (`_worst_pairing`; only the numbers of data qubits and ancillas matter)."""
    if combine == "product" or len(qs) < 2:
        out = 1.0
        for q in qs:
            out *= float(mult_data) if is_data[q] else float(mult_anc)
        return out
    if pair is None:
        raise ValueError("iso_combined: worst-pair needs the pair factors")
    n_d = int(sum(bool(is_data[q]) for q in qs))
    return _worst_pairing(n_d, len(qs) - n_d, float(mult_data), float(mult_anc),
                          float(pair["dd"]), float(pair["da"]), float(pair["aa"]))


@functools.lru_cache(maxsize=4096)
def _worst_pairing(n_d: int, n_a: int, x_d: float, x_a: float, p_dd: float, p_da: float,
                   p_aa: float) -> float:
    """The largest product over the splits of n_d data qubits and n_a ancillas into pairs (each
    its kind's factor) and, for an odd count, one single (its X)."""
    n = n_d + n_a
    if n == 0:
        return 1.0
    if n == 1:
        return x_d if n_d else x_a
    rest = functools.partial(_worst_pairing, x_d=x_d, x_a=x_a, p_dd=p_dd, p_da=p_da, p_aa=p_aa)
    opts = []
    if n % 2:  # the one left single
        opts += [x_d * rest(n_d - 1, n_a)] if n_d else []
        opts += [x_a * rest(n_d, n_a - 1)] if n_a else []
    else:
        opts += [p_dd * rest(n_d - 2, n_a)] if n_d >= 2 else []
        opts += [p_da * rest(n_d - 1, n_a - 1)] if n_d and n_a else []
        opts += [p_aa * rest(n_d, n_a - 2)] if n_a >= 2 else []
    return max(opts)


def iso_select(lb: np.ndarray, p: float, *, is_data: np.ndarray, wait: float | None,
               horizon: float, r_q: float, mult_data: float, mult_anc: float,
               held: frozenset[int], cost_weight: float = 1.0, out: tuple[int, ...] = (),
               room: int = 1, combine: str = "product",
               pair: dict[str, float] | None = None) -> tuple[int, ...]:
    """Level 3: up to `room` qubits to cut out of the running code, `out` already being out.
    Value lb_q min(H, D) (D the minutes to the next local start, `wait`; None: H), cost
    `cost_weight` (X(S + q) - X(S)) p r_q with X(S) the multiplier of the set S out together
    (`iso_combined`; S empty: X(q) - 1, the data or ancilla multiplier less one), S the qubits
    out plus those already picked. Greedy: the qubit with the largest net value, not `held` and
    not out, is added if its net value and damage bound are positive, else the pick stops.
    `cost_weight` 0 bypasses the cost test (any flagged qubit)."""
    span = float(horizon) if wait is None else min(float(horizon), float(wait))
    lb = np.asarray(lb, float)
    picked: list[int] = []
    for _ in range(int(room)):
        now = (*out, *picked)
        x_now = iso_combined(now, is_data, mult_data=mult_data, mult_anc=mult_anc,
                             combine=combine, pair=pair)
        x = np.array([iso_combined((*now, q), is_data, mult_data=mult_data, mult_anc=mult_anc,
                                   combine=combine, pair=pair) for q in range(len(lb))])
        net = lb * span - float(cost_weight) * (x - x_now) * float(p) * float(r_q)
        q = next((q for q in sorted(range(len(net)), key=lambda q: (-net[q], q))
                  if q not in held and q not in now), None)
        if q is None or not (net[q] > 0 and lb[q] > 0):
            break
        picked.append(q)
    return tuple(picked)


def iso_segments(out: list[tuple[float, float, int]], lo: int,
                 hi: int) -> list[tuple[float, tuple[int, ...]]]:
    """    pieces; `out` holds (start, end, qubit). One isolation gives min(end, hi) - max(start, lo),
    as `iso_overlap`."""
    cuts = sorted({lo, hi, *(s for s, _, _ in out if lo < s < hi),
                   *(e for _, e, _ in out if lo < e < hi)})
    pieces = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        qs = tuple(q for s, e, q in out if s <= a and e >= b)
        if qs and b > a:
            pieces.append((b - a, qs))
    return pieces


def rota_due(k: int, period_min: float, n: int) -> float:
    """The minute the rota's k-th retune is due: every qubit once per `period_min`."""
    return k * float(period_min) / n


def iso_factor(w_min: float, span_min: float, x: float) -> float:
    """The LER multiplier of a step whose `span_min` in-service minutes include `w_min` minutes
    of a qubit cut out of the code (multiplier `x` while it is out)."""
    return 1.0 + (float(x) - 1.0) * float(w_min) / float(span_min)


def full_fire(lb: np.ndarray, p_fail: float, bar: float | None) -> tuple[float, bool]:
    """Level 1: the combined damage R = sum lb / P_L(cal), and whether it reaches `bar` (None:
    the level is off)."""
    risk = float(np.sum(lb)) / float(p_fail)
    return risk, bar is not None and risk >= float(bar)


def vor_select(
    value: np.ndarray,
    cost: np.ndarray,
    streak: np.ndarray,
    held: frozenset[int],
    *,
    st: dict,
    bucket_min: float,
    pause_q_min: float,
    overhead_min: float = 0.0,
) -> tuple[tuple[int, ...], int]:
    """The qubits S-vor1 retunes now and how many were live: value above cost on this in-service
    step (`streak` at least 1) and not held by a recent retune, largest net
    value first, at most `vor_k_max` (None: no cap) and as many as the bucket pays for after the
    reaction's fixed `overhead_min`."""
    live = [
        q for q in range(len(value))
        if value[q] > cost[q] and streak[q] >= 1 and q not in held
    ]
    live.sort(key=lambda q: (-(value[q] - cost[q]), q))
    cap = len(live) if st["vor_k_max"] is None else int(st["vor_k_max"])
    fits = len(live)
    if pause_q_min > 0 and math.isfinite(bucket_min):  # no budget: an unlimited bucket
        fits = math.floor((bucket_min - overhead_min) / pause_q_min + 1e-9)
    return tuple(live[: max(0, min(cap, fits))]), len(live)


def benchmark_only(pol, ctx, *, idx: np.ndarray, p_cal: np.ndarray, before: float,
                   **_) -> O.Decision:
    """The `online.decide` of a threshold healer whose benchmark found no qubit past its
    threshold: the benchmark was paid (a reaction, nothing retuned, nothing to accept)."""
    info = {"n_selected": 0, "selected": "", "n_changed": 0, "max_df_mhz": 0.0, "evals": 0,
            "ler_new": before}
    return O.Decision(idx.copy(), None, before, False, idx, p_cal, info, None)


class _Fixed(O.Policy):
    """"""

    def __init__(self, name: str, plan: O.Plan) -> None:
        self.name, self.plan = name, plan

    def select(self, ctx):
        return self.plan


def rate_ratio(now: float, ref: float) -> float:
    """`now` over `ref` (R-reloc's signal): inf when only the reference is 0, NaN when undefined."""
    if math.isnan(now) or math.isnan(ref):
        return math.nan
    if ref > 0:
        return now / ref
    return math.inf if now > 0 else math.nan


def insitu_due(n_qubits: int, period: float, step: int, minute: float) -> tuple[int, ...]:
    """The qubits C-insitu retunes in the step starting at `minute`: qubit q is retuned at minutes
    q * period / n + j * period, so the qubits are staggered evenly in index order and each is
    retuned once per period (a multiple of the step, so each step holds one window of them)."""
    p = int(round(period))
    m0 = int(round(minute)) % p
    return tuple(q for q in range(n_qubits) if m0 * n_qubits <= q * p < (m0 + step) * n_qubits)


def trigger_plan(
    cond: str,
    ctx: O.EpochContext,
    cal: CalState,
    damage: np.ndarray,
    *,
    bench_q: np.ndarray | None = None,
    qubits: tuple[int, ...] | None = None,
    heal_thr: float | None = None,
) -> O.Plan:
    """What a triggered (or rise-ranked periodic) arm retunes once it reacts (S-vor the `qubits`
    its rule chose; a threshold healer every qubit past `heal_thr`, possibly none)."""
    if cond in THRESH_HEAL:
        if heal_thr is None:
            raise ValueError(f"{cond} needs stream.heal_threshold")
        if cond in RISE and bench_q is None:
            raise ValueError(f"{cond} needs the levels of its last benchmark")
        level = ctx.prob.qubit_phys_error(ctx.idx)
        return O.Plan(heal_select(level, bench_q if cond in RISE else None, heal_thr))
    if cond in INSITU:
        if not qubits:
            raise ValueError("C-insitu needs the qubits its schedule chose")
        return O.Plan(tuple(qubits))
    if cond == "S-vor1":
        if not qubits:
            raise ValueError("S-vor1 needs the qubits its value rule chose")
        return O.Plan(tuple(qubits), cal.weights)
    if cond == "S-trig":
        return O.Plan(O.topk(damage, ctx.k), cal.weights)
    raise ValueError(f"not a triggered arm: {cond}")


def _row(chip, d, rate_scale, cond, k, *, variant) -> dict:
    return {
        "chip": chip,
        "condition": cond,
        "variant": variant,
        "k": k,
        "rate_scale": rate_scale,
        "distance": d,
        "ler_new": float("nan"),
        "accepted": False,
        "n_selected": 0,
        "selected": "",
        "n_changed": 0,
        "max_df_mhz": 0.0,
        "evals": 0,
        "reacted": False,
        "alarm": False,
        "risk": float("nan"),
    }


def periodic_phase(chip: int, d: int, mode: str) -> float:
    """Fraction of a period before a chip's first periodic reaction (1 = one full period)."""
    if mode == "zero":
        return 1.0
    return float(np.random.default_rng([O._STREAM, chip, d, _PHASE_TAG]).uniform(0.0, 1.0))


@logger.catch(reraise=True)
def run_stream(
    chip: int,
    d: int,
    rate_scale: float,
    cond: str,
    k: int,
    *,
    cfg: dict,
    scales: dict,
    variant: int = 0,
    setting: float | None = None,
    fault_ref: bool = False,
    setup: Setup | None = None,
    detect=None,
) -> O.ConditionRun:
    """One arm on one chip over the stream horizon. `setting` is the period in minutes of a
    periodic arm (with `stream.periods_min: budget`, None: from the budget) or the alarm threshold
    of a triggered arm; arm 0 ignores it."""
    O.setup_logging()
    if cond not in ARMS:
        raise ValueError(f"unknown stream arm {cond!r}; known: {ARMS}")
    st = settings(cfg)
    name = cond  # the arm as written in the rows; `cond` is its maintenance rule from here on
    cond = rule_of(cond)
    step = int(st["step_min"])
    lay = C.layout(d)
    setup = setup or build_trace(chip, d, rate_scale, cfg, scales=scales, fault_ref=fault_ref)
    trace = setup.trace
    steps = trace.steps
    snake = cfg["snake"]
    shots, attr_shots = int(cfg["shots"][d]), int(cfg["attr_shots"][d])
    thr_heal = cond in THRESH_HEAL  # its retune count is known only after the benchmark
    cost = reaction_cost(cond, lay.N, 0 if thr_heal else k, cfg)
    over = float(st["reaction_overhead_min"])
    cost_min = cost.minutes + over  # the least pause one reaction takes
    if thr_heal and st["heal_threshold"] is None:
        raise ValueError(f"arm {cond} needs stream.heal_threshold")
    trig, periodic = cond in TRIGGERED, cond in PERIODIC
    tune_seed = int(st["tune_seed"])
    select_seed = st["select_seed"] if name in TWO_LEVEL else None  # only ours is selective
    accept_all = (st["accept_check"] == "off" and name in TWO_LEVEL) or cond in SOTA_ARMS
    budget = None if st["budget"] is None else float(st["budget"])
    reloc, insitu = cond in RELOC, cond in INSITU
    sota = reloc or insitu
    if sota and setting is None:
        setting = st["reloc_threshold"] if reloc else st["insitu_period"]
    if sota and setting is None:
        raise ValueError(f"arm {name} needs stream.{'reloc_threshold' if reloc else 'insitu_period'}")
    if insitu and (float(setting) < step or float(setting) % step):
        raise ValueError(f"C-insitu period {setting} min must be a multiple of the step {step} min")
    reloc_ref, reloc_last, n_reloc = math.nan, None, 0  # R-reloc: reference rate, last move, moves
    if (trig or periodic) and setting is None:
        raise ValueError(f"arm {cond} needs a setting (period in minutes or threshold)")
    if periodic and float(setting) < step:
        raise ValueError(f"period {setting} min is shorter than the step {step} min")
    pol = O.FullSnake() if cond == "F" else None
    reloc_pol = O.FullSnake() if reloc else None  # R-reloc moves with F's policy
    syndrome_alarm = cond in SYNDROME_ALARM
    detect = (
        detect if detect is not None else (O._load_detect() if syndrome_alarm else None)
    )
    method = cfg.get("detect_method")
    needs_ev = syndrome_alarm
    init = IF.init_state(cfg, chip, d, scales)  # the chip's calibration for the whole run
    idx, start = init.idx.copy(), init.start
    prob0 = Problem(lay, R.device_at(trace, 0), scales)
    p_cal = prob0.gate_errors(idx)
    bench_q = prob0.qubit_phys_error(idx) if cond in RISE else None
    cal = R.Calibration.fresh(lay.N, lay.C)
    calstate = None
    if trig:
        calstate = cal_state(prob0, idx, p_cal, shots=attr_shots, seed=C.attr_seed(chip, d, 0))
    bucket = Bucket(budget, lay.N, cfg, float(st["bucket_cap"]), min_cap=cost_min)
    refused_due = False  # the pending periodic reaction was already refused once
    pause_until, pause_total, cooldown_until = 0.0, 0.0, 0.0
    cooldown = float(st["cooldown_min"])
    may_pass = st["cooldown_pass"] == "disjoint" and cond in PASS_ARMS
    retuned: list[tuple[float, frozenset[int]]] = []  # (cooldown end, qubits of a reaction)
    vor = cond in VALUE_ARMS
    pause_q = reaction_cost(cond, lay.N, 1, cfg).minutes  # S-vor: one qubit measured and tuned
    vor_hist: list[np.ndarray] = []  # S-vor: single-step damage of every in-service step
    streak = np.zeros(lay.N, dtype=int)  # S-vor: in-service steps running with value above cost
    n_ref = 1  # S-vor: batches pooled in its reference
    chosen: tuple[int, ...] = ()
    next_due = (
        max(step, periodic_phase(chip, d, st["phase"]) * float(setting)) if periodic else math.inf
    )
    plan_sched = schedule_of(st, chip, d)
    two = name in TWO_LEVEL
    lvl_idle = bool(st["level_idle"]) if two else True
    lvl_busy = two and bool(st["level_busy"]) and plan_sched is not None
    full_bar = st["full_bar"] if two and plan_sched is not None else None
    full_gap = (float(st["full_gap_min"])
                if full_bar is not None and st["full_gap_min"] is not None else None)
    last_full: float | None = None  # start minute of the last full recalibration
    rota = (float(st["iso_rota_min"]) if two and st["level_busy"] and st["iso_rota_min"] is not None
            else None)  # the busy level as a fixed rota (`rota_due`)
    rota_k = 0  # retunes of the rota so far: the next is qubit rota_k mod N
    n_retuned = 0  # qubits retuned so far (a whole-chip reaction counts N)
    if (lvl_busy or rota is not None) and (st["iso_mult_data"] is None
                                          or st["iso_mult_anc"] is None):
        raise ValueError(f"{name}: level_busy needs stream.iso_mult_data and iso_mult_anc")
    r_q = pause_q + over  # one qubit's repair time (the pause model), also when cut out
    full_min = reaction_cost("F", lay.N, lay.N, cfg).minutes  # level 1: full Snake on all N
    iso_out: list[tuple[float, float, int]] = []  # isolations: (start, end, qubit)
    busy_until = 0.0  # end of the last isolation: no other reaction starts before it
    iso_k = int(st["iso_max"]) if two else 1
    iso_comb = {"mult_data": st["iso_mult_data"], "mult_anc": st["iso_mult_anc"],
                "combine": st["iso_combine"],
                "pair": {k: st[key] for k, key in ISO_PAIR_KEYS.items()}}
    wait_since: float | None = None  # minute the pending reaction was first held by the schedule
    log_two = two or plan_sched is not None  # write TWO_LEVEL_COLUMNS
    ref_stats: list | None = None
    ref_events: O.Events | None = None
    window: list[list] = []
    run = O.ConditionRun([], [], [], [])
    for t in range(steps + 1):
        t0 = time.time()
        minute = t * step
        in_service = min(1.0, max(0.0, (minute + step - max(minute, pause_until)) / step))
        prob = Problem(lay, R.device_at(trace, t, cal), scales)
        seed = C.ler_seed(chip, d, t)
        start_min = minute + step  # a reaction decided on this step starts at its end
        sched_local = plan_sched is None or plan_sched.local_ok(start_min)
        sched_bound = plan_sched is None or plan_sched.boundary_ok(start_min)
        gate_ok = (sched_bound if whole_chip(cond) else sched_local) and start_min >= busy_until
        wanted = periodic and in_service > 0 and minute >= next_due and t < steps
        if wanted and not gate_ok and wait_since is None:  # waits for the schedule, not refused
            wait_since = float(minute)
        due = wanted and gate_ok and bucket.at(minute) >= cost_min
        refused = wanted and gate_ok and not due and not refused_due
        refused_due = refused_due or refused
        want_ev = needs_ev and (t == 0 or (in_service > 0 and (syndrome_alarm or due)))
        want_ev = want_ev or (reloc and (t == 0 or in_service > 0))
        m = O.measure(prob, idx, shots, seed, events=want_ev)
        reloc_signal, reloc_fresh = math.nan, False
        if reloc and m.events is not None:
            f_now = fire_rate(m.events)
            reloc_fresh = math.isnan(reloc_ref)  # the first step after a move (or the start)
            if reloc_fresh:
                reloc_ref = f_now
            reloc_signal = rate_ratio(f_now, reloc_ref)
        stats_now = None
        if want_ev and syndrome_alarm:
            stats_now = [detect.summarise(m.events[b]) for b in D.BASES]
        if t == 0:
            ref_stats, ref_events = stats_now, m.events
        row = _row(chip, d, rate_scale, name, k, variant=variant)
        row.update(
            epoch=t,
            hour=minute / 60.0,
            minute=minute,
            step_min=step,
            in_service=in_service,
            ler_before=m.ler,
            ler=m.ler,
            ler_saturated=m.saturated,
            shots=shots,
            dev_hash=O.device_hash(prob.chip),
            phys_cost=prob.phys_cost(idx),
            budget=float("nan") if budget is None else budget,
            interval_h=(float(setting) / 60.0) if periodic or insitu else 0.0,
            setting=float("nan") if setting is None else float(setting),
            fault_ref=bool(fault_ref),
            faults=setup.scenario,
            fault_rate_scale=float(cfg.get("fault_rate_scale", 1.0)),
            drift_profile=trace.params.profile,
            cell=str(cfg.get("cell", "")),
            meas_min_per_qubit=float(cfg["meas_min_per_qubit"]),
            bucket_min=bucket.at(minute),
            cooldown_min=cooldown,
            tuning=str(cfg.get("tuning", "")),
            **IF.row_fields(init),
        )
        row["refused"] = bool(refused)
        row.update(reaction_overhead_min=over,
                   heal_threshold=float(st["heal_threshold"]) if thr_heal else float("nan"))
        iso_now = full_now = False
        level = 0
        if log_two:
            row.update(level=0, iso_min=0.0, iso_x=1.0, sched_local=bool(sched_local),
                       sched_boundary=bool(sched_bound), full_risk=float("nan"),
                       sched_wait_min=0.0)
        iso_out = [o for o in iso_out if o[1] > minute]
        pieces = iso_segments(iso_out, minute, minute + step) if in_service > 0 else []
        if pieces:  # qubits were out of the code for part of this step: each piece its multiplier
            span = in_service * step
            px = [(min(float(w), span), iso_combined(qs, lay.is_data, **iso_comb))
                  for w, qs in pieces]
            if len(px) == 1:
                w_iso, x_iso = px[0]
                row.update(ler=row["ler"] * iso_factor(w_iso, span, x_iso), iso_min=w_iso,
                           iso_x=x_iso)
            else:
                f = 1.0 + sum((x - 1.0) * w / span for w, x in px)
                row.update(ler=row["ler"] * f, iso_min=sum(w for w, _ in px),
                           iso_x=max(x for _, x in px))
        damage = None
        if vor and in_service > 0 and 0 < t < steps:
            dmg = syndrome_damage(prob, calstate, stats_now, ref_stats, detect=detect, method=method)
            risk = float(dmg.sum() / calstate.p_fail)
            vor_hist.append(dmg)
            sigma = noise_scale(
                vor_hist, window=int(st["vor_noise_steps"]), minimum=int(st["vor_noise_min"])
            )
            chosen, n_live, above = (), 0, np.zeros(lay.N, dtype=bool)
            batching = False  # live qubits wait: together they do not pay the fixed overhead yet
            gated = False  # live qubits wait for an idle start or a boundary (not refused)
            if sigma is not None:
                p_now = calstate.p_fail + float(dmg.sum())
                value, qcost = repair_value(
                    dmg,
                    sigma,
                    n_ref=n_ref,
                    st=st,
                    p_now=p_now,
                    pause_q_min=pause_q,
                )
                above = value > qcost
                streak = np.where(above, streak + 1, 0)
                held = frozenset().union(*(q for end, q in retuned if minute < end))
                chosen, n_live = vor_select(
                    value, qcost, streak, held,
                    st=st,
                    bucket_min=bucket.at(minute),
                    pause_q_min=pause_q,
                    overhead_min=over,
                )
                if over > 0 and chosen:  # the overhead enters the cost side of the whole reaction
                    o_cost = float(st["vor_pause_weight"]) * p_now * over
                    if not vor_worth(value, qcost, chosen, overhead_cost=o_cost):
                        chosen, batching = (), True
                if two:  # level 1 first: whole chip at a boundary above the bar
                    lb = damage_lower_bound(dmg, sigma, n_ref=n_ref, z=float(st["vor_z"]))
                    if full_bar is not None and sched_bound and start_min >= busy_until:
                        row["full_risk"], full_now = full_fire(lb, calstate.p_fail, full_bar)
                        if (full_now and full_gap is not None and last_full is not None
                                and start_min - last_full < full_gap):
                            full_now = False  # too soon after the last full recalibration
                        if full_now:
                            last_full = float(start_min)
                if full_now:
                    chosen = ()
                elif not (lvl_idle and gate_ok):  # level 2 off, or held by the schedule
                    gated = lvl_idle and n_live > 0
                    chosen = ()
                if gated and wait_since is None:
                    wait_since = float(minute)
                elif n_live == 0 and not full_now:
                    wait_since = None
                out_now = tuple(q for _, e, q in iso_out if e > start_min)
                if (not chosen and not full_now and lvl_busy and rota is None and not sched_local
                        and len(out_now) < iso_k):  # level 3: qubits out of the running code
                    chosen = iso_select(
                        lb, p_now, is_data=lay.is_data,
                        wait=plan_sched.wait_min(start_min, steps * step, step) if lvl_idle else None,
                        horizon=float(st["vor_horizon_min"]), r_q=r_q,
                        mult_data=float(st["iso_mult_data"]), mult_anc=float(st["iso_mult_anc"]),
                        held=held, cost_weight=float(st["iso_cost_weight"]), out=out_now,
                        room=iso_k - len(out_now), combine=iso_comb["combine"],
                        pair=iso_comb["pair"])
                    iso_now = bool(chosen)
            if select_seed is not None and chosen and not full_now:
                taken = frozenset().union(*(q for end, q in retuned if minute < end),
                                          (q for _, e, q in iso_out if e > start_min))
                chosen = random_like(
                    chosen, [q for q in range(lay.N) if q not in taken],
                    select_rng(chip, d, t, select_seed, drift_seed=int(cfg["drift_seed"])))
            if (rota is not None and not chosen and not full_now and not sched_local
                    and start_min >= busy_until
                    and start_min >= rota_due(rota_k, rota, lay.N)):  # the rota's next qubit
                chosen, iso_now = (rota_k % lay.N,), True
                rota_k += 1
            row.update(risk=risk, alarm=n_live > 0,
                       refused=(n_live > 0 and not chosen and not batching and not gated
                                and not full_now and lvl_idle),
                       vor_live=n_live)
            if chosen or full_now:
                damage = dmg
            elif not above.any() and n_ref < int(st["vor_ref_steps"]):  # calm: pool the reference
                ref_stats = [a + b for a, b in zip(ref_stats, stats_now, strict=True)]
                n_ref += 1
        elif trig and in_service > 0 and 0 < t < steps:
            window = (window + [stats_now])[-int(st["window_steps"]) :]
            pooled = [sum((w[i] for w in window[1:]), window[0][i]) for i in range(len(D.BASES))]
            dmg = syndrome_damage(prob, calstate, pooled, ref_stats, detect=detect, method=method)
            risk = float(dmg.sum() / calstate.p_fail)
            alarm = risk >= float(setting)
            ready = alarm and minute >= cooldown_until
            if alarm and not ready and may_pass:
                busy = frozenset().union(*(q for end, q in retuned if minute < end))
                ready = busy.isdisjoint(O.topk(dmg, k))
            if ready and not gate_ok and wait_since is None:  # waits for the schedule
                wait_since = float(minute)
            elif not alarm:  # the alarm dropped: nothing waits any more
                wait_since = None
            ready = ready and gate_ok
            fire = ready and bucket.at(minute) >= cost_min
            row.update(risk=risk, alarm=alarm, refused=ready and not fire)
            if fire:
                damage = dmg
        insitu_qs = insitu_due(lay.N, float(setting), step, minute) if insitu and t < steps else ()
        reloc_now = bool(reloc and not reloc_fresh and t < steps
                         and reloc_signal >= float(setting)
                         and (reloc_last is None or t - reloc_last >= RELOC_LOCKOUT_STEPS))
        if due or damage is not None or reloc_now or insitu_qs:
            ctx = O.EpochContext(
                prob=prob,
                idx=idx.copy(),
                p_cal=p_cal,
                k=lay.N if reloc_now else k,  # a relocation is F's job (k = N: its Snake seed)
                chip=chip,
                distance=d,
                epoch=t,
                variant=variant,
                start=start,
                snake=snake,
                attr_shots=attr_shots,
                tune_seed=tune_seed,
            )
            run_pol = pol
            if trig or cond in RISE or thr_heal:
                plan = O.Plan(None) if full_now else trigger_plan(
                    cond, ctx, calstate, damage, bench_q=bench_q, qubits=chosen,
                    heal_thr=st["heal_threshold"])
                run_pol = _Fixed(cond, plan)
            if reloc_now:  # F's own whole-chip policy, as F's full retune
                run_pol = reloc_pol
            elif insitu_qs:  # the scheduled qubits, retuned as a healer retunes its qubits
                plan = trigger_plan(cond, ctx, calstate, np.zeros(lay.N), qubits=insitu_qs)
                run_pol = _Fixed(cond, plan)
            check_seed = seed if st["accept_seed"] == "same" else seed + _CHECK_SEED
            paid = len(chosen) * pause_q if vor else cost.minutes
            if thr_heal:  # the benchmark, then as many tuned as passed the threshold
                paid = reaction_cost(cond, lay.N, len(plan.qubits), cfg).minutes
            if full_now:  # level 1: full Snake on all N
                paid = full_min
            paid = 0.0 if iso_now else paid + over  # level 3: the code keeps running, no pause
            if sota:  # no pause: the patch stays in service while it is moved or retuned
                paid = 0.0
            decide = benchmark_only if thr_heal and not plan.qubits else O.decide
            dec = decide(
                run_pol,
                ctx,
                idx=idx,
                p_cal=p_cal,
                before=m.ler,
                shots=shots,
                seed=check_seed,
                events=needs_ev,
                recal=O.recalibrator(trace, lay, scales, t, cal),
                accept_all=accept_all,
            )
            if sota and dec.prop is not None and not dec.accepted:
                # A candidate that moves no frequency has no check, and the accept-all verdict
                # rejects it: the idealised arms apply it anyway.
                hit = np.ones(prob.G, bool) if dec.free is None else dec.free[prob.gate_var]
                dec = replace(dec, accepted=True, idx=dec.prop.copy(),
                              p_cal=np.where(hit, prob.gate_errors(dec.prop), p_cal))
            row.update(dec.info)
            row["accepted"] = dec.accepted
            if dec.prop is not None and iso_now:  # level 3: charged on the steps it overlaps
                row["reacted"] = True
                end = start_min + r_q
                busy_until = max(busy_until, end)
                iso_out.extend((float(start_min), end, int(q)) for q in chosen)
                retuned.append((end + cooldown, frozenset(chosen)))
            elif dec.prop is not None:
                row["reacted"] = True
                pause_total += paid
                if not full_now:  # level 1 is outside the bucket
                    bucket.pay(paid)
                pause_until = minute + step + paid
                cooldown_until = pause_until + cooldown
                if may_pass or vor:
                    held_q = range(lay.N) if full_now else chosen if vor else O.topk(damage, k)
                    retuned.append((cooldown_until, frozenset(held_q)))
            if dec.prop is not None:
                n_retuned += lay.N if dec.info.get("selected") == "all" else int(
                    dec.info.get("n_selected", 0))
                if reloc_now:  # the patch moved: the next step's batch is the new reference
                    n_reloc, reloc_last, reloc_ref = n_reloc + 1, t, math.nan
            if dec.prop is not None and log_two:
                level = 1 if full_now else 3 if iso_now else 2
                row.update(level=level if two else 0,
                           sched_wait_min=0.0 if wait_since is None else minute - wait_since)
            wait_since = None
            if periodic:
                refused_due = False
                while next_due <= minute:
                    next_due += float(setting)
            if dec.accepted:
                idx, p_cal = dec.idx, dec.p_cal
                cal = dec.cal if dec.cal is not None else cal
                if needs_ev and dec.after is not None:
                    ref_events = dec.after.events
                    window = []
                    if syndrome_alarm:
                        ref_stats = [detect.summarise(ref_events[b]) for b in D.BASES]
                    n_ref, streak = 1, np.zeros(lay.N, dtype=int)  # S-vor: a new reference
                if trig:
                    calstate = cal_state(
                        prob, idx, p_cal, shots=attr_shots, seed=C.attr_seed(chip, d, 1000 * t + k)
                    )
            elif full_now and dec.prop is not None:
                # a rejected whole-chip retune (level 1) still paid its
                # benchmark: a new reference on its reading of the unchanged chip and this step's
                # batch, so the same drift does not alarm again
                p_cal = prob.gate_errors(idx)
                ref_events, ref_stats, window = m.events, stats_now, []
                n_ref, streak = 1, np.zeros(lay.N, dtype=int)
                calstate = cal_state(
                    prob, idx, p_cal, shots=attr_shots, seed=C.attr_seed(chip, d, 1000 * t + k))
            if cond in RISE and dec.prop is not None:  # the benchmark it just paid for
                after = Problem(lay, R.device_at(trace, t, cal), scales)
                bench_q = after.qubit_phys_error(idx)
        if log_two:
            row.update(retunes=n_retuned, retunes_per_day=n_retuned * 1440.0 / (minute + step))
        if reloc:
            row.update(n_reloc=n_reloc, reloc_signal=reloc_signal)
        if insitu:
            row["insitu_qubits"] = ";".join(str(q) for q in insitu_qs)
        row.update(pause_min=pause_total, wall_s=time.time() - t0)
        run.rows.append(row)
        run.idx_history.append(idx.copy())
        run.proposals.append(None)
        run.free.append(None)
    return run


# --- the grid --------------------------------------------------------------------------------


def grid_jobs(cfg: dict) -> list[tuple]:
    """(chip, d, rate_scale, condition, k, variant, setting, fault_ref). Periodic arms run once per
    period of `stream.periods_min`, triggered arms once per threshold of `stream.thresholds`; k as
    (F and RS retune all N, condition 0 has k 0). With a fault scenario
    every job gets a reference twin (`stream.reference: arm`), or only arm 0 does (`zero`)."""
    st = settings(cfg)
    unknown = set(cfg["conditions"]) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown stream arms {sorted(unknown)}; known: {ARMS}")
    spec = FI.scenario(cfg.get("faults"))
    has_faults = bool(spec["events"] or spec["random"])
    ref_mode = str(st["reference"])
    if ref_mode not in ("arm", "zero", "off"):
        raise ValueError(f"stream.reference must be arm, zero or off, not {ref_mode!r}")
    jobs = []
    for d in cfg["distances"]:
        n = C.layout(d).N
        if cfg.get("k_abs"):  # a fixed k at every distance
            ks = sorted({min(int(k), n) for k in cfg["k_abs"]})
        else:
            ks = sorted({O.k_of(f, n) for f in cfg["k_fracs"]})
        for rs in cfg["rate_scales"]:
            for chip in cfg["chips"]:
                for cond in cfg["conditions"]:
                    if rule_of(cond) == "0":
                        combos = [(0, 0, None)]
                    else:
                        if cond in SOTA_ARMS:
                            values = [None]
                        elif cond in TRIGGERED:
                            values = st["thresholds"]
                        else:
                            values = st["periods_min"]
                        kv = ([(n, 0)] if cond == "F" or cond in SOTA_ARMS
                              else [(k, 0) for k in ks])
                        combos = [
                            (k, v, None if s is None else float(s)) for s in values for k, v in kv
                        ]
                    for k, v, s in combos:
                        jobs.append((chip, d, rs, cond, k, v, s, False))
                        twin = ref_mode == "arm" or (ref_mode == "zero" and rule_of(cond) == "0")
                        if has_faults and twin:
                            jobs.append((chip, d, rs, cond, k, v, s, True))
    return jobs


def job_rows(cfg: dict, scales: dict, job: tuple) -> list[dict]:
    chip, d, rs, cond, k, v, s, ref = job
    run = run_stream(
        chip, d, rs, cond, k, cfg=cfg, scales=scales, variant=v, setting=s, fault_ref=ref
    )
    logger.info(
        "stream chip={} d={} cond={} k={} setting={} ref={}: mean ler {:.3e}, pause {:.0f} min",
        chip,
        d,
        cond,
        k,
        s,
        ref,
        float(np.mean([r["ler"] for r in run.rows])),
        run.rows[-1]["pause_min"],
    )
    return run.rows


