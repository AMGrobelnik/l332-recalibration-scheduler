"""Fault injection: device events at known times on top of a drift trace (faults.yaml).

A scenario lists `events` (a time in hours, a kind, targets as a list or "random k", and any
magnitude key of the kind) and `random` rates (per qubit or per coupler per day; Poisson times,
uniform over the horizon). `realise` turns a scenario into concrete `Fault`s for one chip on the
fault stream of (seed, chip, distance), so every arm of a chip sees the same faults; `apply` writes
them into a trace by reusing the drift mechanisms:

* `tls_defect`: a new TLS slot on the qubit, centred on its idle frequency of the shared initial
  tuning (plus `detuning_mhz`), present from the event step on (the arrival mechanism);
* `coupler_miscal`: a step (or ramp) in the CZ conditional-phase walk of the couplers; it resets
  when the coupler is recalibrated, as `control_miscal` does;
* `profile_change`: the trace is generated with gates (`drift.generate_trace`): the mechanisms of
  the new profile start at the event step, scaled by `rate`; the old ones that it lacks freeze;
* `t1_dip`: the chip-wide T1 multiplier (`global_t1`) drops to `factor` and recovers
  exponentially;
* `burst_train`: radiation bursts at `per_hour` for `duration_min` on top of the burst mechanism.

`null=True` builds the same structure with every magnitude zero (empty TLS slot, zero phase, flat
multipliers, gated-off mechanisms). Its device is identical in every error rate to the fault-free
trace, so a reference run on it matches the faulted run exactly up to the first fault onset.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from l332qt import device as D
from l332qt import drift as R

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "faults.yaml"
KINDS = (
    "tls_defect",
    "freq_jump",
    "coupler_miscal",
    "profile_change",
    "t1_dip",
    "burst_train",
)
QUBIT_KINDS = frozenset({"tls_defect", "freq_jump"})
_FAULT_STREAM = 7401
NEVER = R.NEVER


def load_config(path: Path | None = None) -> dict:
    try:
        raw = yaml.safe_load((path or DEFAULT_CONFIG).read_text())
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f"cannot read fault config: {err}") from err
    unknown = set(raw.get("kinds", {})) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown fault kinds {sorted(unknown)}")
    return raw


def scenario(spec: str | dict | None, *, path: Path | None = None) -> dict:
    """A scenario by name (from faults.yaml) or inline; None or "none" is the empty scenario.
    Returns {"seed", "events", "random", "name"} with each event's kind defaults filled in."""
    raw = load_config(path)
    if spec is None or spec == "none":
        body, name = {}, "none"
    elif isinstance(spec, str):
        table = raw.get("scenarios", {})
        if spec not in table:
            raise ValueError(f"unknown fault scenario {spec!r}; known: {sorted(table)}")
        body, name = table[spec] or {}, spec
    else:
        body, name = spec, str(spec.get("name", "inline"))
    kinds = raw.get("kinds", {})
    events = []
    for ev in body.get("events", []) or []:
        kind = ev.get("kind")
        if kind not in KINDS:
            raise ValueError(f"unknown fault kind {kind!r}; known: {KINDS}")
        if "hour" not in ev:
            raise ValueError(f"fault event {ev} needs an hour")
        events.append({**kinds.get(kind, {}), **ev})
    rand = {}
    for kind, rate in (body.get("random") or {}).items():
        if kind not in ("tls_defect", "freq_jump", "coupler_miscal"):
            raise ValueError(f"random faults support qubit and coupler kinds, not {kind}")
        rand[kind] = {**kinds.get(kind, {}), **rate}
    return {
        "name": name,
        "seed": int(body.get("seed", raw.get("seed", 0))),
        "events": events,
        "random": rand,
    }


@dataclass(frozen=True)
class Fault:
    """One realised fault. `step` is its onset (trace index); `qubits` and `couplers` are its
    targets (empty for chip-wide kinds); `params` its magnitudes."""

    fid: int
    kind: str
    step: int
    qubits: tuple[int, ...]
    couplers: tuple[int, ...]
    params: dict[str, Any] = field(default_factory=dict)

    def touched_qubits(self, lay: D.Layout) -> frozenset[int]:
        """Qubits whose retune can repair the fault (a coupler's two qubits); empty: chip-wide."""
        out = set(self.qubits)
        for c in self.couplers:
            out.update(int(q) for q in lay.couplers[c])
        return frozenset(out)

    def record(self, lay: D.Layout, step_minutes: int) -> dict:
        return {
            "fault_id": self.fid,
            "kind": self.kind,
            "step": self.step,
            "hour": self.step * step_minutes / 60.0,
            "qubits": " ".join(map(str, self.qubits)),
            "couplers": " ".join(map(str, self.couplers)),
            "touched": " ".join(map(str, sorted(self.touched_qubits(lay)))),
            "params": ";".join(f"{k}={v}" for k, v in sorted(self.params.items())),
        }


def _stream(seed: int, chip: int, d: int) -> np.random.Generator:
    return np.random.default_rng([seed, chip, d, _FAULT_STREAM])


def pools(lay: D.Layout) -> dict[str, np.ndarray]:
    """Qubit pools for random targets: all, data qubits in the bulk (four couplers), data qubits
    on the boundary (fewer)."""
    deg = np.bincount(lay.couplers.ravel(), minlength=lay.N)
    data = np.asarray(lay.is_data, bool)
    return {
        "random": np.arange(lay.N),
        "random-bulk": np.flatnonzero(data & (deg == deg[data].max())),
        "random-boundary": np.flatnonzero(data & (deg < deg[data].max())),
    }


def _targets(
    spec: Any, n: int, rng: np.random.Generator, pool: dict[str, np.ndarray] | None = None
) -> tuple[int, ...]:
    """Explicit targets, or "random k" (any of n), "random-bulk k" / "random-boundary k" (data
    qubits, from `pool`)."""
    if isinstance(spec, str):
        parts = spec.split()
        table = pool or {"random": np.arange(n)}
        if len(parts) != 2 or parts[0] not in table:
            raise ValueError(f"targets must be a list or '<{'|'.join(table)}> k', got {spec!r}")
        cand = table[parts[0]]
        k = int(parts[1])
        if not 0 < k <= len(cand):
            raise ValueError(f"cannot pick {k} of {len(cand)} targets")
        return tuple(sorted(int(x) for x in rng.choice(cand, k, replace=False)))
    out = tuple(int(x) for x in spec)
    if any(not 0 <= x < n for x in out):
        raise ValueError(f"targets {out} out of range 0..{n - 1}")
    return out


def _step_of(hour: float, step_minutes: int, steps: int) -> int:
    s = int(round(float(hour) * 60.0 / step_minutes))
    if not 1 <= s <= steps:
        raise ValueError(f"fault at hour {hour} is outside steps 1..{steps}")
    return s


def _draw(kind: str, ev: dict, rng: np.random.Generator) -> dict[str, Any]:
    """Concrete magnitudes: a two-element list is a uniform range, {choice: [...]} one of them."""
    keep = {k: v for k, v in ev.items() if k not in ("kind", "hour", "targets")}
    for k, v in list(keep.items()):
        if isinstance(v, list) and len(v) == 2 and all(isinstance(x, int | float) for x in v):
            keep[k] = float(rng.uniform(*v))
        elif isinstance(v, dict) and "choice" in v:
            opts = list(v["choice"])
            keep[k] = opts[int(rng.integers(len(opts)))]
    return keep


def realise(
    spec: dict,
    *,
    chip: int,
    d: int,
    params: R.DriftParams,
    lay: D.Layout,
    rate_scale: float = 1.0,
) -> list[Fault]:
    """The faults of scenario `spec` (see `scenario`) on one chip; `rate_scale` multiplies the
    random rates. Deterministic in (scenario seed, chip, d), so every arm sees the same faults."""
    rng = _stream(spec["seed"], chip, d)
    steps, sm = params.steps, int(params.step_minutes)
    out: list[Fault] = []
    for ev in spec["events"]:
        kind = ev["kind"]
        step = _step_of(ev["hour"], sm, steps)
        qs: tuple[int, ...] = ()
        cs: tuple[int, ...] = ()
        if kind in QUBIT_KINDS:
            qs = _targets(ev.get("targets", "random 1"), lay.N, rng, pools(lay))
        elif kind == "coupler_miscal":
            cs = _targets(ev.get("targets", "random 1"), lay.C, rng)
        out.append(Fault(len(out), kind, step, qs, cs, _draw(kind, ev, rng)))
    for kind, rate in spec["random"].items():
        on_qubit = kind in QUBIT_KINDS
        per_day = rate.get("per_qubit_per_day" if on_qubit else "per_coupler_per_day")
        if per_day is None:
            raise ValueError(f"random {kind} needs a per-target rate per day")
        n_t = lay.N if on_qubit else lay.C
        lam = float(per_day) * rate_scale * params.hours / 24.0
        counts = rng.poisson(lam, size=n_t)
        for t in np.flatnonzero(counts):
            for _ in range(counts[t]):
                step = int(rng.integers(1, steps + 1))
                ev = {k: v for k, v in rate.items() if not k.startswith("per_")}
                tg = (int(t),)
                qs, cs = (tg, ()) if on_qubit else ((), tg)
                out.append(Fault(len(out), kind, step, qs, cs, _draw(kind, ev, rng)))
    if sum(f.kind == "profile_change" for f in out) > 1:
        raise ValueError("at most one profile_change per scenario")
    out.sort(key=lambda f: (f.step, f.fid))
    return [replace(f, fid=i) for i, f in enumerate(out)]


# --- writing faults into a trace -------------------------------------------------------------


def profile_gates(
    faults: list[Fault], params: R.DriftParams, *, null: bool = False
) -> tuple[R.DriftParams, R.Gates | None]:
    """Parameters and gates of a trace with the scenario's profile change (none: unchanged)."""
    change = [f for f in faults if f.kind == "profile_change"]
    if not change:
        return params, None
    f = change[0]
    table = R.profiles()
    to = str(f.params.get("to"))
    if to not in table:
        raise ValueError(f"profile_change to unknown profile {to!r}")
    old, new = set(params.mechanisms), set(table[to])
    steps = params.steps
    after = np.arange(steps) >= f.step  # increment h moves state h to h + 1
    rate = 0.0 if null else float(f.params.get("rate", 1.0))
    gates: R.Gates = {}
    for m in new - old:
        gates[m] = np.where(after, rate, 0.0)
    if not null:
        for m in old - new:
            gates[m] = np.where(after, 0.0, 1.0)
    mechs = tuple(m for m in R.ALL_MECHANISMS if m in old | new)
    return replace(params, mechanisms=mechs), gates


def _copy(trace: R.DriftTrace) -> R.DriftTrace:
    kw = {}
    for name in trace.__dataclass_fields__:
        v = getattr(trace, name)
        kw[name] = v.copy() if isinstance(v, np.ndarray | D.Chip) else v
    return R.DriftTrace(**kw)


def tls_strength(f: Fault, rate0: float) -> float:
    """Peak extra relaxation rate (1/us) of a defect: `t1_factor` cuts the qubit's T1 at the
    defect's frequency by that factor (rate0 is the relaxation rate there before it); otherwise
    the TLS's own T1 at resonance, `t1_us`."""
    if "t1_factor" in f.params:
        fac = float(f.params["t1_factor"])
        if not 0 < fac <= 1:
            raise ValueError(f"t1_factor must be in (0, 1], got {fac}")
        return (1.0 / fac - 1.0) * rate0
    return 1.0 / float(f.params.get("t1_us", 10.0))


def excursion_end(tr: R.DriftTrace, f: Fault) -> int:
    """    steps, at least one) if given, else past the horizon (permanent, as before)."""
    if "duration_hours" not in f.params:
        return tr.steps + 1
    dur = float(f.params["duration_hours"]) * 60.0 / tr.params.step_minutes
    return min(tr.steps + 1, f.step + max(1, int(round(dur))))


def _add_tls(tr: R.DriftTrace, f: Fault, idle_ghz: np.ndarray, *, null: bool) -> None:
    n, s = tr.tls_f.shape[1], tr.tls_f.shape[2]
    q = f.qubits[0]
    centre0 = float(idle_ghz[q]) + float(f.params.get("detuning_mhz", 0.0)) * 1e-3
    rate0 = float(D.relax_rate(R.device_at(tr, f.step), q, centre0))
    b = tr.base
    b.tls_f = np.concatenate([b.tls_f, np.zeros((n, 1))], axis=1)
    b.tls_w = np.concatenate([b.tls_w, np.ones((n, 1))], axis=1)
    b.tls_a = np.concatenate([b.tls_a, np.zeros((n, 1))], axis=1)
    centre = float(idle_ghz[q]) + float(f.params.get("detuning_mhz", 0.0)) * 1e-3
    b.tls_f[q, s] = centre
    b.tls_w[q, s] = float(f.params.get("width_mhz", 5.0)) * 1e-3
    b.tls_a[q, s] = 0.0 if null else tls_strength(f, rate0)
    col = np.zeros((tr.tls_f.shape[0], n, 1))
    col[:, q, 0] = centre
    tr.tls_f = np.concatenate([tr.tls_f, col], axis=2)
    act = np.zeros((tr.active.shape[0], n, 1), dtype=bool)
    end = excursion_end(tr, f)
    act[f.step : end, q, 0] = True
    tr.active = np.concatenate([tr.active, act], axis=2)
    if f.params.get("dephasing_follows_t1") and not null:
        if "t1_factor" not in f.params:
            raise ValueError("dephasing_follows_t1 needs t1_factor")
        tr.kphi_events = (*tr.kphi_events, (q, f.step, end, 1.0 / float(f.params["t1_factor"])))
    tr.jump_counts = np.concatenate(
        [tr.jump_counts, np.zeros((*tr.jump_counts.shape[:2], 1), int)], axis=2
    )
    tr.jump_rates_hz = np.concatenate([tr.jump_rates_hz, np.zeros((n, 1))], axis=1)
    hour = np.full((n, 1), NEVER, dtype=int)
    hour[q, 0] = f.step
    tr.arrival_hour = np.concatenate([tr.arrival_hour, hour], axis=1)


def _ensure_ctrl(tr: R.DriftTrace, lay: D.Layout) -> None:
    if tr.ctrl_sq is None:
        tr.ctrl_sq = np.zeros((tr.steps + 1, lay.N))
        tr.ctrl_cz = np.zeros((tr.steps + 1, lay.C))


def _onset(tr: R.DriftTrace, f: Fault) -> np.ndarray:
    """0 before the fault, 1 from its step on, or a linear ramp over `ramp_min`."""
    t = np.arange(tr.steps + 1)
    ramp = float(f.params.get("ramp_min", 0.0)) / tr.params.step_minutes
    if ramp > 0:
        return np.clip((t - f.step + 1) / ramp, 0.0, 1.0)
    return (t >= f.step).astype(float)


def cz_phase(f: Fault, cz_error: float) -> float:
    """CZ phase error of a miscalibration: `error_factor` multiplies the coupler's CZ error at the
    initial tuning (the twirled phase error 0.75 sin^2(phi/2) adds the difference), else
    `phase_rad`."""
    if "error_factor" in f.params:
        add = max(0.0, float(f.params["error_factor"]) - 1.0) * float(cz_error)
        return float(2.0 * np.arcsin(np.sqrt(min(1.0, add / 0.75))))
    return float(f.params.get("phase_rad", 0.2))


def _miscal(tr: R.DriftTrace, f: Fault, cz_err: np.ndarray, *, null: bool) -> None:
    shape = _onset(tr, f)
    for c in f.couplers:
        phase = 0.0 if null else cz_phase(f, cz_err[c])
        tr.ctrl_cz[:, c] = tr.ctrl_cz[:, c] + phase * shape


def _freq_jump(tr: R.DriftTrace, f: Fault, lay: D.Layout, *, null: bool) -> None:
    """The qubit's true frequency steps by `jump_mhz` (sign from `sign`, default +1); reset when
    the qubit is recalibrated, as `freq_drift`."""
    if tr.freq_walk is None:
        tr.freq_walk = np.zeros((tr.steps + 1, lay.N))
    if null:
        return
    jump = float(f.params.get("jump_mhz", 10.0)) * 1e-3 * float(f.params.get("sign", 1.0))
    shape = _onset(tr, f)
    for q in f.qubits:
        tr.freq_walk[:, q] = tr.freq_walk[:, q] + jump * shape


def _t1_dip(tr: R.DriftTrace, f: Fault, *, null: bool) -> None:
    if tr.global_t1 is None:
        tr.global_t1 = np.ones(tr.steps + 1)
    if null:
        return
    t = np.arange(tr.steps + 1)
    age_h = (t - f.step) * tr.params.dt_hours
    depth = 1.0 - float(f.params.get("factor", 0.5))
    if "duration_hours" in f.params:  # a box: T1 x factor for the duration, then back
        on = (t >= f.step) & (age_h < float(f.params["duration_hours"]))
        dip = np.where(on, 1.0 - depth, 1.0)
    else:  # an instant drop that recovers exponentially
        tau = float(f.params.get("recover_hours", 2.0))
        dip = np.where(t >= f.step, 1.0 - depth * np.exp(-np.maximum(age_h, 0.0) / tau), 1.0)
    tr.global_t1 = tr.global_t1 * dip


def _burst_train(
    tr: R.DriftTrace, f: Fault, lay: D.Layout, rng: np.random.Generator, *, null: bool
) -> None:
    steps = tr.steps
    if tr.burst_frac is None:
        tr.burst_frac = np.zeros(steps + 1)
        tr.burst_mask = np.zeros((steps + 1, lay.N), dtype=bool)
    p = tr.params
    dur = max(1, int(round(float(f.params.get("duration_min", 30)) / p.step_minutes)))
    window = np.arange(f.step, min(steps, f.step + dur - 1) + 1)
    mean = float(f.params.get("per_hour", 3600.0)) / 3600.0 * p.burst_batch_s
    count = rng.poisson(mean, size=len(window))
    centre = rng.integers(lay.N, size=len(window))
    if null:
        return
    occupancy = p.burst_decay_ms * 1e-3 / p.burst_batch_s
    dist = np.linalg.norm(lay.xy[:, None, :] - lay.xy[None, :, :], axis=2)
    foot = int(f.params.get("footprint_qubits", p.burst_footprint_qubits))
    near = np.argsort(dist, axis=1, kind="stable")[:, :foot]
    for t, c, q0 in zip(window, count, centre, strict=True):
        if c > 0:
            tr.burst_frac[t] = min(1.0, tr.burst_frac[t] + c * occupancy)
            tr.burst_mask[t, near[q0]] = True


def apply(
    trace: R.DriftTrace,
    faults: list[Fault],
    lay: D.Layout,
    *,
    idle_ghz: np.ndarray,
    cz_error: np.ndarray | None = None,
    seed: int = 0,
    null: bool = False,
) -> R.DriftTrace:
    """A copy of `trace` with `faults` written in (profile changes are made by `profile_gates`
    when the trace is generated). `idle_ghz` is each qubit's idle frequency at the initial tuning,
    where a TLS defect lands; `cz_error` each coupler's CZ error there (for `error_factor`).
    With `null` the structure is the same and every magnitude zero."""
    tr = _copy(trace)
    rng = np.random.default_rng([seed, _FAULT_STREAM, 1])
    if any(f.kind == "coupler_miscal" for f in faults):
        _ensure_ctrl(tr, lay)
        if cz_error is None and any("error_factor" in f.params for f in faults):
            raise ValueError("error_factor needs the CZ errors of the initial tuning")
    for f in faults:
        if f.kind == "tls_defect":
            _add_tls(tr, f, idle_ghz, null=null)
        elif f.kind == "freq_jump":
            _freq_jump(tr, f, lay, null=null)
        elif f.kind == "coupler_miscal":
            _miscal(tr, f, np.zeros(lay.C) if cz_error is None else cz_error, null=null)
        elif f.kind == "t1_dip":
            _t1_dip(tr, f, null=null)
        elif f.kind == "burst_train":
            _burst_train(tr, f, lay, rng, null=null)
        elif f.kind != "profile_change":
            raise ValueError(f"unknown fault kind {f.kind!r}")
    return tr
