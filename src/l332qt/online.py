"""The pieces the day-long loop (`stream.run_stream`) shares: configuration, reaction costs,
measurement, the Snake retune and the accept-or-restore step.

A reaction picks qubits and Snake re-tunes them, optionally with attribution weights
w_g = S_g / use count. The new frequencies are kept only if an LER check with the same shot seed
does not get worse (`ler_new <= ler_before`); otherwise the old frequencies are restored exactly.
Every arm replays the identical drift trace and uses identical shot seeds for a given chip, so the
arms are paired.
"""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymatching
import yaml
from l332qt import common as C
from l332qt import device as D
from l332qt import drift as R
from l332qt import qec
from l332qt.snake import Problem, Snake
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "online.yaml"
SCHEDULES = ("fixed", "budget", "stream")
MEASURE_ALL = frozenset({"H", "F"})  # arms that re-characterise every qubit
TUNE_ALL = frozenset({"F"})  # arms that re-tune every qubit
_SNAKE_TAG = 7  # seed-stream tag of every retune's Snake generator (`EpochContext.gen`)
_STREAM = 9001  # first seed entry of every stream here, disjoint from common.ARM_CODES
COLUMNS = (
    "chip",
    "condition",
    "variant",
    "k",
    "rate_scale",
    "distance",
    "epoch",
    "hour",
    "ler_before",
    "ler_new",
    "accepted",
    "ler",
    "n_selected",
    "selected",
    "n_changed",
    "max_df_mhz",
    "evals",
    "phys_cost",
    "shots",
    "dev_hash",
    "wall_s",
    "budget",
    "interval_h",
    "reacted",
    "pause_min",
    "drift_profile",
)
_SINKS: set[Path] = set()


def setup_logging(path: Path | None = None) -> None:
    """Add the file sink once."""
    target = path or ROOT / "results" / "logs" / "online.log"
    if target in _SINKS:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.add(target, level="INFO", rotation="5 MB")
    _SINKS.add(target)


# --- configuration ---------------------------------------------------------------------------


def load_online_config(path: Path | None = None) -> dict:
    """Read online.yaml, the defaults every grid of scan.yaml starts from."""
    try:
        raw = yaml.safe_load((path or DEFAULT_CONFIG).read_text())
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f"cannot read online config: {err}") from err
    if raw.get("schedule", "fixed") not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, not {raw['schedule']!r}")
    return raw


# --- pause cost and budget schedule ---------------------------------------------------------


@dataclass(frozen=True)
class ReactionCost:
    """What one reaction of an arm asks of the device: qubits re-characterised and re-tuned."""

    measured: int
    tuned: int
    minutes: float


def reaction_cost(cond: str, n: int, k: int, cfg: dict) -> ReactionCost:
    """Device pause of one reaction of `cond` on N qubits with k selected.

    0 costs nothing; H (the healers) re-characterises all N and tunes k; F does both on all N;
    S (LogiCAL) re-characterises and tunes k. The per-qubit minutes scale the Snake paper's roughly 0.5 h of
    re-characterisation and 1 h of re-calibration at 68 qubits linearly; the linear scaling is an
    assumption.
    """
    if cond == "0":
        return ReactionCost(0, 0, 0.0)
    k = min(k, n)
    measured = n if cond in MEASURE_ALL else k
    tuned = n if cond in TUNE_ALL else k
    minutes = measured * float(cfg["meas_min_per_qubit"]) + tuned * float(
        cfg["tune_min_per_qubit"]
    )
    return ReactionCost(measured, tuned, minutes)


def full_retune_minutes(n: int, cfg: dict) -> float:
    """Pause of one full retune: N qubits measured and N tuned."""
    return n * (float(cfg["meas_min_per_qubit"]) + float(cfg["tune_min_per_qubit"]))


def resolve_scales(cfg: dict) -> dict[str, float]:
    """Error scales: a dict in the config, or the cached/computed calibration of common.calibrate."""
    sc = cfg["scales"]
    if isinstance(sc, dict):
        return {k: float(v) for k, v in sc.items()}
    return C.calibrate(C.load_config())["scales"]


def k_of(frac: float, n_qubits: int) -> int:
    return max(1, round(frac * n_qubits))


# --- measurement ---------------------------------------------------------------------------

Events = dict[
    str, np.ndarray
]  # memory basis -> (shots, n_detectors) boolean detection events


@dataclass
class Measurement:
    """"""

    ler: float
    events: Events | None = None
    saturated: int = 0  # bases whose failure rate reached qec.SATURATED (`ler` then caps there)


def _sample_events(
    circ, shots: int, seed: int, batch: int = 200_000, *, decoder=None, keep=True
):
    """Failures and detection events of `shots` memory experiments; the shot stream, matching and
    batching are those of qec.count_failures, so the failure count is identical. `decoder` is the
    circuit whose error model the matching uses (default: `circ` itself)."""
    dem = (decoder or circ).detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circ.compile_detector_sampler(seed=seed)
    fails, done, dets = 0, 0, []
    while done < shots:
        b = min(batch, shots - done)
        det, obs = sampler.sample(b, separate_observables=True)
        fails += int((matching.decode_batch(det) != obs).any(axis=1).sum())
        if keep:
            dets.append(det)
        done += b
    if not keep:
        return fails, None
    if not dets:
        return fails, np.zeros((0, circ.num_detectors), dtype=bool)
    return fails, np.concatenate(dets)


BURST_SEED = 104_729  # seed offset of the burst shots of a batch


def measure(
    prob: Problem,
    idx: np.ndarray,
    shots: int,
    seed: int,
    *,
    events: bool = False,
) -> Measurement:
    """In-service LER of `idx` on the device `prob`; with `events` also the detection events.

    If the device is in a burst hour (drift `burst`), a fraction `burst_frac` of the shots runs on
    the burst device and is decoded with the nominal error model (the decoder does not know about
    the burst); the remaining shots use the seed of the burst-free batch.

    The decoder's weights are the true current noise (an informed decoder)."""
    burst = prob.chip.in_burst()
    if burst is None and not events:
        res = qec.ler(prob, idx, shots, seed)
        return Measurement(res["ler_round"], saturated=res["saturated"])
    circs = qec.circuits_for(prob, idx)
    n_b = 0 if burst is None else min(shots, round(prob.chip.burst_frac[0] * shots))
    hit = None
    if n_b:
        hit = qec.circuits_for(Problem(prob.lay, burst, prob.scales), idx)
    fails: dict[str, int] = {}
    det: Events = {}
    for i, b in enumerate(D.BASES):
        fails[b], ev = _sample_events(
            circs[b][0],
            shots - n_b,
            seed + i,
            keep=events,
        )
        if hit is not None:
            f2, ev2 = _sample_events(
                hit[b][0],
                n_b,
                seed + i + BURST_SEED,
                decoder=circs[b][0],
                keep=events,
            )
            fails[b] += f2
            ev = None if ev is None else np.concatenate([ev, ev2])
        if ev is not None:
            det[b] = ev
    eps = float(
        np.mean([qec.per_round(fails[b] / shots, prob.lay.rounds) for b in D.BASES])
    )
    return Measurement(eps, det if events else None, saturated=qec.saturated(fails, shots))


# --- epoch context and policies ------------------------------------------------------------


@dataclass(kw_only=True)
class EpochContext:
    """Everything a policy may look at in one epoch (`prob` is the drifted device)."""

    prob: Problem
    idx: np.ndarray  # current accepted frequencies (grid indices)
    p_cal: np.ndarray  # (G,) per-gate error at the gate's last calibration
    k: int
    chip: int
    distance: int
    epoch: int
    variant: int
    start: int  # seed variable of the Snake traversal
    snake: dict
    attr_shots: int
    tune_seed: int = 0

    def gen(self, tag: int) -> np.random.Generator:
        extra = [self.tune_seed] if self.tune_seed else []  # 0: the stream every old run used
        return np.random.default_rng(
            [_STREAM, self.chip, self.distance, self.epoch, tag, self.k, self.variant, *extra]
        )


@dataclass
class Plan:
    """What to re-tune and how: `qubits` None means every qubit."""

    qubits: tuple[int, ...] | None
    weights: np.ndarray | None = None


def per_qubit(prob: Problem, x: np.ndarray) -> np.ndarray:
    """Aggregate a per-gate quantity to qubits: its 1Q and idle gates plus half of each of its CZs
    (the aggregation of qec.attribute, whose own helper is local to that function)."""
    lay, N, C_ = prob.lay, prob.N, prob.C
    q = x[:N] + x[N + C_ :]
    np.add.at(q, lay.couplers[:, 0], 0.5 * x[N : N + C_])
    np.add.at(q, lay.couplers[:, 1], 0.5 * x[N : N + C_])
    return q


def topk(score: np.ndarray, k: int) -> tuple[int, ...]:
    return tuple(int(x) for x in np.argsort(-np.asarray(score), kind="stable")[:k])


class Policy:
    """A condition: choose what to re-tune. `propose` turns the choice into new frequencies."""

    name = "?"

    def select(self, ctx: EpochContext) -> Plan | None:
        raise NotImplementedError

    def propose(
        self, ctx: EpochContext
    ) -> tuple[np.ndarray, tuple[int, ...] | None, int] | None:
        """(new idx, selected qubits or None for all, evaluations), or None for no retune."""
        plan = self.select(ctx)
        if plan is None:
            return None
        return retune(ctx, plan)


def _load_detect():
    """The syndrome-statistics module, imported only by the arms that read syndromes."""
    try:
        return importlib.import_module("l332qt.detect")
    except ModuleNotFoundError as err:
        if err.name != "l332qt.detect":
            raise
        raise RuntimeError(
            "the syndrome arms need l332qt.detect (src/l332qt/detect.py), which is missing"
        ) from err


class FullSnake(Policy):
    name = "F"

    def select(self, ctx):
        return Plan(None)


def retune(
    ctx: EpochContext, plan: Plan
) -> tuple[np.ndarray, tuple[int, ...] | None, int]:
    """Snake on the plan's qubits (all if None) from the current frequencies, with the plan's
    weights; returns (new idx, the qubits, evaluations)."""
    prob, sn, S = ctx.prob, ctx.snake, ctx.snake["scope"]
    run = prob.reweighted(plan.weights) if plan.weights is not None else prob
    gen = ctx.gen(_SNAKE_TAG)
    s = Snake(run, ctx.idx, rng=gen, hop_factor=sn["hop_factor"], radius=sn["radius"])
    if plan.qubits is None:
        s.run(prob.centres(S, ctx.start), S, max_sweeps=sn["retune_max_sweeps"])
    else:
        s.run(
            prob.centres(S, ctx.start, plan.qubits),
            S,
            free=prob.free_vars(plan.qubits, S),
            max_sweeps=sn["retune_max_sweeps"],
        )
    return s.idx.copy(), plan.qubits, s.evals


# --- the loop --------------------------------------------------------------------------------


def device_hash(ch: D.Chip) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    for k in sorted(ch.__dataclass_fields__):
        h.update(np.ascontiguousarray(getattr(ch, k)).tobytes())
    return h.hexdigest()[:12]


@lru_cache(maxsize=64)
def _initial_tuning(
    chip: int, d: int, scales: tuple, snake: tuple, tune_seed: int = 0
) -> tuple[np.ndarray, int]:
    """Full Snake on the pre-drift chip: the shared starting point of every condition. A nonzero"""
    sc = dict(snake)
    prob = C.problem(chip, d, dict(scales))
    extra = (tune_seed,) if tune_seed else ()
    start = int(C.rng(chip, d, "start", *extra).integers(prob.nvar))
    s = C.tune(prob, sc["scope"], start, C.rng(chip, d, "a0", *extra), snake_cfg=sc)
    return s.idx.copy(), start


def initial_state(
    chip: int, d: int, scales: dict, snake: dict, tune_seed: int = 0
) -> tuple[np.ndarray, int]:
    idx, start = _initial_tuning(
        chip, d, tuple(sorted(scales.items())), tuple(sorted(snake.items())), int(tune_seed)
    )
    return idx.copy(), start


def recalibrator(
    trace: R.DriftTrace, lay: D.Layout, scales: dict, hour: int, cal: R.Calibration
):
    """For a trace with resettable mechanisms: a function from the variables a reaction frees
    (None: all) to (the device problem after recalibrating them at `hour`, the new state).
    A freed qubit's idle variable recalibrates the qubit, a freed coupler variable the CZ."""
    if not trace.resettable:
        return None

    def recal(free: np.ndarray | None) -> tuple[Problem, R.Calibration]:
        n = lay.N
        if free is None:
            free = np.ones(n + lay.C, dtype=bool)
        new = cal.recalibrated(hour, free[:n], free[n:])
        return Problem(lay, R.device_at(trace, hour, new), scales), new

    return recal


@dataclass
class ConditionRun:
    rows: list[dict]
    idx_history: list[np.ndarray]  # accepted frequencies after each epoch's decision
    proposals: list[np.ndarray | None]  # candidate of each epoch (None: no retune)
    free: list[
        np.ndarray | None
    ]  # variables the retune was allowed to move (None: all)


@dataclass
class Decision:
    """One reaction: the candidate, the accept-or-revert outcome and the state after it."""

    prop: np.ndarray | None  # candidate frequencies (None: the arm did not react)
    free: np.ndarray | None  # variables the retune was allowed to move (None: all)
    ler: float  # in-service LER after the decision
    accepted: bool
    idx: np.ndarray  # accepted frequencies after the decision
    p_cal: np.ndarray
    info: dict  # row fields describing the reaction
    after: Measurement | None  # the check measurement of the candidate
    cal: R.Calibration | None = (
        None  # calibration state after the decision (resettable drift)
    )


def decide(
    pol: Policy,
    ctx: EpochContext,
    *,
    idx: np.ndarray,
    p_cal: np.ndarray,
    before: float,
    shots: int,
    seed: int,
    events: bool = False,
    recal=None,
    accept_all: bool = False,
) -> Decision:
    """Propose, then accept only a candidate whose same-seed LER check is not worse.

    With `accept_all` the check batch is still measured and its pause still charged by
    the caller, but every candidate that changes the frequencies is kept.

    With `recal` (see `recalibrator`) a reaction first recalibrates the qubits and couplers it
    frees (re-characterisation re-centres their frequencies and resets their control errors),
    then Snake re-tunes on the recalibrated device; the check measures the candidate there, and a
    rejection reverts the frequencies and the recalibration together."""
    prob = ctx.prob
    cal_after = None
    if recal is None:
        out = pol.propose(ctx)
    else:
        plan = pol.select(ctx)
        out = None
        if plan is not None:
            freed = (
                None
                if plan.qubits is None
                else prob.free_vars(plan.qubits, ctx.snake["scope"])
            )
            prob, cal_after = recal(freed)
            out = retune(replace(ctx, prob=prob), plan)
    if out is None:
        return Decision(None, None, before, False, idx, p_cal, {}, None)
    new, sel, evals = out
    free = None if sel is None else prob.free_vars(sel, ctx.snake["scope"])
    prop = np.asarray(new).copy()
    df = np.abs(prob.freqs(prop) - prob.freqs(idx))
    same = bool(np.array_equal(prop, idx)) and recal is None
    hit = np.ones(prob.G, bool) if free is None else free[prob.gate_var]
    new_cal = np.where(hit, prob.gate_errors(prop), p_cal)
    after = None if same else measure(prob, prop, shots, seed, events=events)
    ler_new = before if after is None else after.ler
    info = {
        "n_selected": prob.N if sel is None else len(sel),
        "selected": "all" if sel is None else " ".join(map(str, sel)),
        "n_changed": C.changed(prop, idx),
        "max_df_mhz": float(df.max() * 1e3),
        "evals": int(evals),
        "ler_new": ler_new,
    }
    if accept_all:
        # the check ran and its verdict is ignored; a candidate that moves nothing is still not
        # a repair (the default path's `not same` guard; `after` is None exactly when `same`)
        accepted = after is not None and not same
    else:
        accepted = ler_new <= before and not same  # accept only a non-worsening check
    if not accepted:
        return Decision(prop, free, before, False, idx, p_cal, info, after)
    return Decision(
        prop, free, ler_new, True, prop.copy(), new_cal, info, after, cal_after
    )


# --- the grid ------------------------------------------------------------------------------


