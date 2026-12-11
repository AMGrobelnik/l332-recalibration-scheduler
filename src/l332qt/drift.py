"""Noise drift of the relaxation (T1) landscape: a trace generated once, a device read at hour t.

Extends device.DriftModel / device.apply_drift (E2's event-based drift: one lognormal T1 kick, one
Gaussian TLS shift and a fixed number of new TLS hits per event) with a time-resolved model:

* TLS spectral diffusion: centre displacement after t hours has std 2*D*sqrt(t) (Klimov 2018).
* Telegraphic jumps: each TLS toggles between its home frequency and a fixed offset (uniform in
  +-jump_max) at a Poisson rate drawn log-uniformly per TLS.
* New TLS arrivals: Poisson, uniform frequency in the band, calibrated by `calibrate_arrival_rate`.
* Background T1: multiplicative lognormal random walk.

These four (the profile `all`) are drawn from one stream in a fixed order, so `all` reproduces the
original traces bit for bit. Six further mechanisms, each on its own stream (`NEW_MECHANISMS`):

* `freq_drift`: each qubit's frequency walks away from its commanded value; a recalibration of the
  qubit re-centres it (the offset is the walk since that qubit's last calibration).
* `dephasing_drift`: lognormal walk of each qubit's flux-noise amplitude (Chip.kphi).
* `control_miscal`: 1Q over-rotation and CZ conditional-phase angles walk from their calibrated
  values; the Pauli-twirled error is added to the gate and resets when the gate is recalibrated.
* `global_t1`: one chip-wide Ornstein-Uhlenbeck walk of log T1 (temperature-like).
* `burst`: radiation bursts decay in about 30 ms, so a burst is not a device state over an hour:
  it hits a fraction of the shots of a measurement batch, during which a cluster of qubits has its
  T1 suppressed (see `online.measure`).
* `readout_drift`: lognormal walk of each qubit's readout error.

A profile (`profiles` in drift.yaml) switches mechanisms on; every stream is drawn whether its
mechanism is on or not, so a profile is a subset of one fixed realisation.

Time step. `step_minutes` (default 60) sets the step of the trace; index t of every array is the
state after t steps. Every mechanism is scaled so that its statistics per hour do not depend on the
step: Gaussian walks step by sigma * sqrt(dt), Poisson counts have mean rate * dt, the
Ornstein-Uhlenbeck walk decays by exp(-dt / tau), and a burst is drawn per measurement batch (one
batch per step), so its per-batch distribution is unchanged. At 60 minutes every factor is exactly
1.0 and the traces are bit-identical to the hourly model.

Gates. `generate_trace(gates=...)` multiplies a mechanism's increments step by step (0 freezes it,
1 leaves it as drawn): the mechanism of a mid-run profile change (`l332qt.faults`). Gated count
processes are thinned (or topped up) from a separate stream, so the main streams, and with them
every ungated mechanism, are identical to the ungated trace.

Qubit and coupler
f_max are never touched. One `rate_scale` multiplies every rate or step size; 0 gives an identical
device at every hour (the legacy T1 walk is only switched off by 0, as before). A trace depends
only on (base chip, chip seed, drift seed, parameters, layout), so every condition replays it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from l332qt import device as D
from loguru import logger
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "drift.yaml"
_LOG_STATE = {"ready": False}
LEGACY_MECHANISMS = ("tls_diffusion", "tls_jumps", "tls_arrivals", "t1_walk")
NEW_MECHANISMS = (
    "freq_drift",
    "dephasing_drift",
    "control_miscal",
    "global_t1",
    "burst",
    "readout_drift",
)
MECHANISMS = (*LEGACY_MECHANISMS, *NEW_MECHANISMS)
# Each extended mechanism draws from its own stream (`_ext_stream`), off unless a profile names it; kept out of MECHANISMS so the
# profiles that predate them (and `mixed_realistic`, "every mechanism") are unchanged.
#   cal_growth: per-gate error p0 (10^(dt / T) - 1) added, dt since that gate's last calibration,
#     T log-normal per gate;
#   common_ctrl: a 1Q over-rotation and CZ phase walk shared by each group of qubits on one
#     controller; a qubit's offset is the walk since its own last calibration;
#   sq_drift: Ornstein-Uhlenbeck multiplier on each qubit's 1Q gate error;
#   noisy_group: a fixed set of qubits with readout and 1Q error multiplied throughout.
EXT_MECHANISMS = ("cal_growth", "common_ctrl", "sq_drift", "noisy_group")
ALL_MECHANISMS = (*MECHANISMS, *EXT_MECHANISMS)
_NEW_STREAM = 7301  # first seed entry of the new mechanisms' streams
_GATE_STREAM = 7302  # seed entry of the stream that thins or tops up gated count processes
_EXT_STREAM = 7303  # first seed entry of the extended mechanisms' streams
NEVER = 10**9
Gates = dict[str, np.ndarray]  # mechanism -> (steps,) multiplier on its increments


def setup_logging(path: Path | None = None) -> None:
    """Add the file sink once."""
    if _LOG_STATE["ready"]:
        return
    target = path or ROOT / "results" / "logs" / "drift.log"
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.add(target, level="INFO", rotation="5 MB")
    _LOG_STATE["ready"] = True


@dataclass(frozen=True)
class DriftParams:
    rate_scale: float = 1.0
    hours: int = 72
    diffusion_mhz_per_sqrt_hour: float = 2.5
    jump_rate_hz: tuple[float, float] = (5e-5, 5e-3)
    jump_max_mhz: float = 60.0
    arrival_per_qubit_per_hour: float = 0.0
    arrival_band_ghz: float = 1.0
    arrival_t1_us: tuple[float, float] = (3.0, 20.0)
    arrival_width_ghz: tuple[float, float] = (0.002, 0.008)
    t1_sigma_per_day: float = 0.1
    profile: str = "all"
    mechanisms: tuple[str, ...] = LEGACY_MECHANISMS
    freq_drift_mhz_per_sqrt_hour: float = 0.1
    dephasing_sigma_per_day: float = 0.2
    ctrl_sq_rad_per_sqrt_hour: float = 0.005
    ctrl_cz_rad_per_sqrt_hour: float = 0.01
    global_t1_sigma: float = 0.15
    global_t1_tau_hours: float = 20.0
    burst_per_hour: float = 360.0
    burst_decay_ms: float = 30.0
    burst_batch_s: float = 1.0
    burst_footprint_qubits: int = 30
    burst_t1_factor: float = 0.05
    readout_sigma_per_day: float = 0.2
    readout_max: float = 0.5
    step_minutes: int = 60
    # Ornstein-Uhlenbeck form of the per-qubit T1 and readout walks (fitted to IBM calibration snapshots):
    # a tau of 0 (the default) keeps the random walk, so every old trace is unchanged.
    t1_ou_sigma: float = 0.0  # stationary std of each qubit's log T1
    t1_ou_tau_hours: float = 0.0
    readout_ou_sigma: float = 0.0  # stationary std of each qubit's log readout error
    readout_ou_tau_hours: float = 0.0
    # Student-t of this many degrees of freedom, scaled to unit variance (0: Gaussian, unchanged).
    readout_ou_df: float = 0.0
    growth_p0_sq: float = 1e-3  # cal_growth: error scale p0 of each 1Q gate
    growth_p0_cz: float = 1e-3  # cal_growth: error scale p0 of each CZ
    growth_t_mean_hours: float = 14.08  # cal_growth: mean of the log-normal decade time T
    growth_t_sigma: float = 0.5  # cal_growth: std of log T
    common_group_size: int = 97  # common_ctrl: qubits per controller (consecutive qubit indices)
    common_sq_rad_per_sqrt_hour: float = 0.0  # common_ctrl: 1Q over-rotation walk per group
    common_cz_rad_per_sqrt_hour: float = 0.0  # common_ctrl: CZ phase walk per group
    sq_ou_sigma: float = 0.0  # sq_drift: stationary std of each qubit's log 1Q error multiplier
    sq_ou_tau_hours: float = 24.0
    sq_ou_df: float = 0.0  # sq_drift: Student-t kicks as readout_ou_df
    noisy_frac: float = 0.0  # noisy_group: share of qubits in the group
    noisy_readout_factor: float = 1.0
    noisy_sq_factor: float = 1.0

    def on(self, mechanism: str) -> bool:
        return mechanism in self.mechanisms

    @property
    def dt_hours(self) -> float:
        """Length of one step in hours (exactly 1.0 at the default step)."""
        return self.step_minutes / 60.0

    @property
    def steps(self) -> int:
        """Steps in the horizon; `hours` must be a whole number of steps."""
        total = 60 * int(self.hours)
        if int(self.step_minutes) < 1 or total % int(self.step_minutes):
            raise ValueError(
                f"hours {self.hours} is not a whole number of {self.step_minutes}-minute steps"
            )
        return total // int(self.step_minutes)


def load_config(path: Path | None = None) -> dict:
    try:
        return yaml.safe_load((path or DEFAULT_CONFIG).read_text())
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f"cannot read drift config: {err}") from err


def _mechs(entry: Any) -> list[str]:
    """A profile is a list of mechanisms or a mapping {mechanisms: [...], params: {...}}."""
    return list(entry["mechanisms"]) if isinstance(entry, dict) else list(entry)


def profiles(path: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Profile name -> mechanisms, from the `profiles` block of drift.yaml."""
    raw = load_config(path).get("profiles") or {"all": list(LEGACY_MECHANISMS)}
    out = {str(k): tuple(_mechs(v)) for k, v in raw.items()}
    for name, mechs in out.items():
        unknown = set(mechs) - set(ALL_MECHANISMS)
        if unknown:
            raise ValueError(f"profile {name}: unknown mechanisms {sorted(unknown)}")
    return out


@logger.catch(reraise=True)
def load_params(
    path: Path | None = None,
    *,
    rate_scale: float | None = None,
    profile: str | None = None,
) -> DriftParams:
    """Read drift.yaml; `rate_scale` and `profile` override the file's values."""
    raw = load_config(path)
    fields = DriftParams.__dataclass_fields__
    kw: dict[str, Any] = {
        k: (tuple(v) if isinstance(v, list) else v)
        for k, v in raw.items()
        if k in fields and k != "mechanisms"
    }
    if rate_scale is not None:
        kw["rate_scale"] = rate_scale
    name = profile or str(raw.get("profile", "all"))
    table = profiles(path)
    if name not in table:
        raise ValueError(f"unknown drift profile {name!r}; known: {sorted(table)}")
    entry = (raw.get("profiles") or {}).get(name)
    overrides = entry.get("params", {}) if isinstance(entry, dict) else {}
    unknown = set(overrides) - set(fields)
    if unknown:
        raise ValueError(f"profile {name}: unknown params {sorted(unknown)}")
    kw.update({k: (tuple(v) if isinstance(v, list) else v) for k, v in overrides.items()})
    kw.update(profile=name, mechanisms=table[name])
    p = DriftParams(**kw)
    if p.rate_scale < 0 or p.hours < 1:
        raise ValueError("rate_scale must be >= 0 and hours >= 1")
    _ = p.steps  # the step must divide the horizon
    return p


@dataclass
class DriftTrace:
    """Everything the device at each hour needs; immutable by convention."""

    params: DriftParams
    base: D.Chip  # padded with free TLS slots for the arrivals
    tls_f: np.ndarray  # (H+1, N, S) centres, GHz
    active: np.ndarray  # (H+1, N, S) bool: defect present
    t1_factor: np.ndarray  # (H+1, N) multiplier on t1ref
    jump_counts: np.ndarray  # (H, N, S) jumps in each hour
    jump_rates_hz: np.ndarray  # (N, S) per-TLS rate before rate_scale
    arrival_hour: np.ndarray  # (N, S) first hour present (0 = at birth; huge = never)
    n_arrivals: int
    # New mechanisms: None when the mechanism is off.
    freq_walk: np.ndarray | None = None  # (H+1, N) qubit frequency walk, GHz
    kphi_factor: np.ndarray | None = None  # (H+1, N) multiplier on kphi
    ctrl_sq: np.ndarray | None = None  # (H+1, N) 1Q over-rotation walk, rad
    ctrl_cz: np.ndarray | None = None  # (H+1, C) CZ conditional-phase walk, rad
    global_t1: np.ndarray | None = None  # (H+1,) chip-wide multiplier on t1ref
    burst_frac: np.ndarray | None = None  # (H+1,) fraction of shots inside a burst
    burst_mask: np.ndarray | None = None  # (H+1, N) qubits the hour's burst covers
    p_meas: np.ndarray | None = None  # (H+1, N) readout error
    growth_t_q: np.ndarray | None = None  # (N,) decade time T of each 1Q gate, hours
    growth_t_c: np.ndarray | None = None  # (C,) decade time T of each CZ, hours
    common_sq: np.ndarray | None = None  # (H+1, G) shared 1Q over-rotation walk per group, rad
    common_cz: np.ndarray | None = None  # (H+1, G) shared CZ phase walk per group, rad
    group_q: np.ndarray | None = None  # (N,) controller group of each qubit
    group_c: np.ndarray | None = None  # (C,) controller group of each coupler (its first qubit's)
    sq_factor: np.ndarray | None = None  # (H+1, N) multiplier on each qubit's 1Q gate error
    noisy: np.ndarray | None = None  # (N,) bool: the persistently noisy group
    # (qubit, first step, end step, kphi multiplier) of each dephasing excursion (`faults`): on
    # from the first step to before the end, unless the qubit was recalibrated at or after its start
    kphi_events: tuple = ()

    @property
    def steps(self) -> int:
        """Index of the last state (states 0..steps)."""
        return self.tls_f.shape[0] - 1

    @property
    def hours(self) -> int:
        """Horizon in hours (equal to `steps` at the default 60-minute step)."""
        return self.steps * int(self.params.step_minutes) // 60

    @property
    def resettable(self) -> bool:
        """A recalibration changes the device (frequency offsets or control errors)."""
        return (self.freq_walk is not None or self.ctrl_sq is not None
                or self.growth_t_q is not None or self.common_sq is not None
                or bool(self.kphi_events))


@dataclass(frozen=True)
class Calibration:
    """Hour at which each qubit and each coupler was last calibrated."""

    qubit_hour: np.ndarray  # (N,) int
    coupler_hour: np.ndarray  # (C,) int

    @staticmethod
    def fresh(n_qubits: int, n_couplers: int) -> Calibration:
        return Calibration(
            np.zeros(n_qubits, dtype=int), np.zeros(n_couplers, dtype=int)
        )

    def recalibrated(
        self, hour: int, qubits: np.ndarray, couplers: np.ndarray
    ) -> Calibration:
        """A copy with the boolean masks `qubits` (N,) and `couplers` (C,) set to `hour`."""
        return Calibration(
            np.where(qubits, int(hour), self.qubit_hour),
            np.where(couplers, int(hour), self.coupler_hour),
        )


def _per_step(gate: np.ndarray, ndim: int) -> np.ndarray:
    """A (steps,) gate shaped to broadcast against (steps, ...) increments."""
    return np.asarray(gate, float).reshape(-1, *[1] * (ndim - 1))


def _walk(
    rng: np.random.Generator,
    hrs: int,
    shape: tuple,
    step: float,
    gate: np.ndarray | None = None,
) -> np.ndarray:
    """(hrs+1, *shape) Gaussian random walk from 0; unit normals times `step` per step, each
    increment times `gate` (none: unchanged)."""
    inc = rng.standard_normal((hrs, *shape)) * step
    if gate is not None:
        inc = inc * _per_step(gate, inc.ndim)
    w = np.cumsum(inc, axis=0)
    return np.concatenate([np.zeros((1, *shape)), w], axis=0)


def _ou(z: np.ndarray, a: float, sigma: float, gate: np.ndarray | None = None) -> np.ndarray:
    """(steps+1, ...) Ornstein-Uhlenbeck walk from 0 driven by unit normals `z` (steps, ...):
    x[t+1] = a x[t] + z[t] sqrt(1 - a^2) sigma, stationary std `sigma`. As `global_t1`, a gate of
    0 holds the state and any other value scales the kick."""
    kick = z * (np.sqrt(1.0 - a**2) * sigma)
    x = np.zeros((z.shape[0] + 1, *z.shape[1:]))
    for h in range(z.shape[0]):
        if gate is None:
            x[h + 1] = a * x[h] + kick[h]
        else:
            x[h + 1] = x[h] if gate[h] == 0 else a * x[h] + kick[h] * gate[h]
    return x


def heavy_tails(z: np.ndarray, df: float) -> np.ndarray:
    """Unit normals `z` mapped quantile for quantile onto a Student-t of `df` (> 2) degrees of
    freedom scaled to unit variance: the same draws, heavier tails (computed from the upper tail
    so that large |z| keep their precision)."""
    if df <= 2:
        raise ValueError(f"heavy tails need df > 2 (finite variance), got {df}")
    t = np.sign(z) * stats.t.isf(stats.norm.sf(np.abs(z)), df)
    return t / np.sqrt(df / (df - 2.0))


def _gate_counts(
    counts: np.ndarray,
    gate: np.ndarray,
    mean: np.ndarray | float,
    rng: np.random.Generator,
    *,
    allow_more: bool,
) -> np.ndarray:
    """Poisson counts (steps, ...) with per-step rate multiplier `gate`: binomial thinning where
    the gate is below 1, extra Poisson(mean * (gate - 1)) where above (exact for Poisson)."""
    g = _per_step(gate, counts.ndim)
    if np.any(g < 0):
        raise ValueError("a gate must be non-negative")
    if not allow_more and np.any(g > 1):
        raise ValueError("this count process can only be thinned (gate <= 1)")
    keep = rng.binomial(counts, np.clip(g, 0.0, 1.0) * np.ones(counts.shape))
    more = np.maximum(g - 1.0, 0.0) * np.broadcast_to(mean, counts.shape)
    return keep + (rng.poisson(more) if np.any(more > 0) else 0)


def _stream(chip_seed: int, drift_seed: int, mechanism: str) -> np.random.Generator:
    code = NEW_MECHANISMS.index(mechanism)
    return np.random.default_rng([chip_seed, drift_seed, _NEW_STREAM, code])


def _new_mechanisms(
    p: DriftParams,
    n: int,
    *,
    chip_seed: int,
    drift_seed: int,
    layout: D.Layout | None,
    gates: Gates | None = None,
) -> dict[str, np.ndarray | None]:
    """Draw every new mechanism on its own stream; the arrays of the ones that are off are None.
    Shapes and draws do not depend on rate_scale, which only scales them."""
    hrs, scale, dt = p.steps, p.rate_scale, p.dt_hours
    rt = np.sqrt(dt)
    gates = gates or {}
    out: dict[str, np.ndarray | None] = {}
    needs_layout = {"control_miscal", "burst"} & set(p.mechanisms)
    if needs_layout and layout is None:
        raise ValueError(f"mechanisms {sorted(needs_layout)} need the layout")
    n_c = layout.C if layout is not None else 0
    rng = _stream(chip_seed, drift_seed, "freq_drift")
    step = p.freq_drift_mhz_per_sqrt_hour * 1e-3 * scale * rt
    out["freq_walk"] = _walk(rng, hrs, (n,), step, gates.get("freq_drift"))
    rng = _stream(chip_seed, drift_seed, "dephasing_drift")
    step = p.dephasing_sigma_per_day * np.sqrt(dt / 24.0) * scale
    g = gates.get("dephasing_drift")
    out["kphi_factor"] = np.exp(_walk(rng, hrs, (n,), step, g))
    rng = _stream(chip_seed, drift_seed, "control_miscal")
    g = gates.get("control_miscal")
    out["ctrl_sq"] = _walk(rng, hrs, (n,), p.ctrl_sq_rad_per_sqrt_hour * scale * rt, g)
    out["ctrl_cz"] = _walk(
        rng, hrs, (n_c,), p.ctrl_cz_rad_per_sqrt_hour * scale * rt, g
    )
    rng = _stream(chip_seed, drift_seed, "global_t1")
    a = np.exp(-dt / p.global_t1_tau_hours)
    kick = rng.standard_normal(hrs) * np.sqrt(1.0 - a**2) * p.global_t1_sigma * scale
    g = gates.get("global_t1")
    x = np.zeros(hrs + 1)
    for h in range(hrs):
        if g is None:
            x[h + 1] = a * x[h] + kick[h]
        else:  # a gate of 0 holds the state, any other value scales the kick
            x[h + 1] = x[h] if g[h] == 0 else a * x[h] + kick[h] * g[h]
    out["global_t1"] = np.exp(x)
    rng = _stream(chip_seed, drift_seed, "burst")
    u = rng.uniform(size=hrs + 1)
    centre = rng.integers(n, size=hrs + 1)
    mean = p.burst_per_hour / 3600.0 * p.burst_batch_s * scale  # per batch = per step
    g = gates.get("burst")
    if g is not None:  # state t follows increment t - 1
        mean = mean * np.concatenate([[0.0], np.asarray(g, float)])
    count = stats.poisson.ppf(u, mean) if np.any(mean > 0) else np.zeros(hrs + 1)
    count[0] = 0  # the calibration at hour 0 is taken outside a burst
    occupancy = p.burst_decay_ms * 1e-3 / p.burst_batch_s
    out["burst_frac"] = np.minimum(1.0, count * occupancy)
    mask = np.zeros((hrs + 1, n), dtype=bool)
    if layout is not None:
        dist = np.linalg.norm(layout.xy[:, None, :] - layout.xy[None, :, :], axis=2)
        near = np.argsort(dist, axis=1, kind="stable")[:, : p.burst_footprint_qubits]
        for h in np.flatnonzero(count > 0):
            mask[h, near[centre[h]]] = True
    out["burst_mask"] = mask
    rng = _stream(chip_seed, drift_seed, "readout_drift")
    g = gates.get("readout_drift")
    if p.readout_ou_tau_hours > 0:  # same stream, same draws, OU instead of the walk
        a = np.exp(-dt / p.readout_ou_tau_hours)
        z = rng.standard_normal((hrs, n))
        if p.readout_ou_df > 0:
            z = heavy_tails(z, p.readout_ou_df)
        log_ro = _ou(z, a, p.readout_ou_sigma * scale, g)
    else:
        step = p.readout_sigma_per_day * np.sqrt(dt / 24.0) * scale
        log_ro = _walk(rng, hrs, (n,), step, g)
    out["p_meas"] = np.minimum(p.readout_max, D.P_MEAS * np.exp(log_ro))
    keys = {
        "freq_drift": ("freq_walk",),
        "dephasing_drift": ("kphi_factor",),
        "control_miscal": ("ctrl_sq", "ctrl_cz"),
        "global_t1": ("global_t1",),
        "burst": ("burst_frac", "burst_mask"),
        "readout_drift": ("p_meas",),
    }
    for mech, names in keys.items():
        if not p.on(mech):
            for k in names:
                out[k] = None
    return out


def _ext_stream(chip_seed: int, drift_seed: int, mechanism: str) -> np.random.Generator:
    code = EXT_MECHANISMS.index(mechanism)
    return np.random.default_rng([chip_seed, drift_seed, _EXT_STREAM, code])


def lognormal_mu(mean: float, sigma: float) -> float:
    """The log-mean mu of a log-normal with this mean and log-std: mean = exp(mu + sigma^2 / 2)."""
    return float(np.log(mean) - 0.5 * sigma**2)


def _ext_mechanisms(
    p: DriftParams, n: int, *, chip_seed: int, drift_seed: int, layout: D.Layout | None
) -> dict[str, np.ndarray | None]:
    """The extended mechanisms that are on, each on its own stream (`EXT_MECHANISMS`); every
    field of one that is off stays None, and nothing is drawn for it."""
    hrs, scale, dt = p.steps, p.rate_scale, p.dt_hours
    out: dict[str, np.ndarray | None] = {}
    needs_layout = {"cal_growth", "common_ctrl"} & set(p.mechanisms)
    if needs_layout and layout is None:
        raise ValueError(f"mechanisms {sorted(needs_layout)} need the layout")
    if p.on("cal_growth"):
        rng = _ext_stream(chip_seed, drift_seed, "cal_growth")
        mu = lognormal_mu(p.growth_t_mean_hours, p.growth_t_sigma)
        out["growth_t_q"] = np.exp(mu + p.growth_t_sigma * rng.standard_normal(n))
        out["growth_t_c"] = np.exp(mu + p.growth_t_sigma * rng.standard_normal(layout.C))
    if p.on("common_ctrl"):
        rng = _ext_stream(chip_seed, drift_seed, "common_ctrl")
        size = int(p.common_group_size)
        if size < 1:
            raise ValueError(f"common_group_size must be >= 1, got {size}")
        group_q = np.arange(n) // size
        n_g = int(group_q.max()) + 1
        rt = np.sqrt(dt)
        out["common_sq"] = _walk(rng, hrs, (n_g,), p.common_sq_rad_per_sqrt_hour * scale * rt)
        out["common_cz"] = _walk(rng, hrs, (n_g,), p.common_cz_rad_per_sqrt_hour * scale * rt)
        out["group_q"] = group_q
        out["group_c"] = group_q[layout.couplers[:, 0]]
    if p.on("sq_drift"):
        rng = _ext_stream(chip_seed, drift_seed, "sq_drift")
        z = rng.standard_normal((hrs, n))
        if p.sq_ou_df > 0:
            z = heavy_tails(z, p.sq_ou_df)
        x = _ou(z, np.exp(-dt / p.sq_ou_tau_hours), p.sq_ou_sigma * scale)
        out["sq_factor"] = np.exp(x)
    if p.on("noisy_group"):
        rng = _ext_stream(chip_seed, drift_seed, "noisy_group")
        k = int(round(p.noisy_frac * n))
        noisy = np.zeros(n, dtype=bool)
        noisy[rng.choice(n, size=k, replace=False)] = True
        out["noisy"] = noisy
    return out


@logger.catch(reraise=True)
def generate_trace(
    chip: D.Chip,
    chip_seed: int,
    drift_seed: int,
    params: DriftParams,
    *,
    layout: D.Layout | None = None,
    gates: Gates | None = None,
) -> DriftTrace:
    """Simulate the whole horizon up front. Streams are drawn in a fixed order, so a trace is a pure
    function of its arguments; `chip` should be the chip sampled from `chip_seed`. `layout` (the
    chip's surface-code layout) is needed by `control_miscal` (couplers) and `burst` (geometry).
    `gates` (mechanism -> (steps,) multipliers, see the module docstring) is for mid-run changes;
    none, the default, is the ungated trace."""
    setup_logging()
    p = params
    gates = gates or {}
    unknown = set(gates) - set(MECHANISMS)
    if unknown:
        raise ValueError(f"gates for unknown mechanisms {sorted(unknown)}")
    rng = np.random.default_rng([chip_seed, drift_seed])
    grng = np.random.default_rng([chip_seed, drift_seed, _GATE_STREAM])
    n, s0, hrs, scale = len(chip.fmax), chip.tls_f.shape[1], p.steps, p.rate_scale
    dt = p.dt_hours
    rt = np.sqrt(dt)
    for mech, g in gates.items():
        if np.shape(g) != (hrs,):
            raise ValueError(f"gate of {mech} must have shape ({hrs},), got {np.shape(g)}")
    lam_arrival = p.arrival_per_qubit_per_hour * scale * dt
    arrivals = rng.poisson(lam_arrival, size=(hrs, n))
    kept = arrivals
    if "tls_arrivals" in gates:
        kept = _gate_counts(
            arrivals, gates["tls_arrivals"], lam_arrival, grng, allow_more=False
        )
    extra = int(arrivals.sum(axis=0).max())
    s = s0 + extra
    base = chip.copy()
    pad = (n, extra)
    base.tls_f = np.concatenate([chip.tls_f, np.zeros(pad)], axis=1)
    base.tls_w = np.concatenate([chip.tls_w, np.ones(pad)], axis=1)
    base.tls_a = np.concatenate([chip.tls_a, np.zeros(pad)], axis=1)
    arrival_hour = np.full((n, s), 10**9, dtype=int)
    arrival_hour[:, :s0] = 0
    fill = np.zeros(n, dtype=int)
    for h, q in zip(*np.nonzero(arrivals), strict=True):
        for j in range(arrivals[h, q]):
            k = s0 + fill[q]
            fill[q] += 1
            base.tls_f[q, k] = base.fmax[q] - rng.uniform(0.0, p.arrival_band_ghz)
            base.tls_w[q, k] = rng.uniform(*p.arrival_width_ghz)
            base.tls_a[q, k] = 1.0 / rng.uniform(*p.arrival_t1_us)
            if j < kept[h, q]:  # a gated-out arrival keeps its draws and never appears
                arrival_hour[q, k] = h + 1  # arrives during step h, present at step h + 1
    arrivals = kept
    # Spectral diffusion: unit normals scaled, so rate_scale only rescales the same walk.
    sigma = (
        2.0 * (p.diffusion_mhz_per_sqrt_hour * 1e-3) * scale * rt
    )  # GHz per step, 2 D sqrt(dt)
    inc = rng.standard_normal((hrs, n, s)) * sigma
    if "tls_diffusion" in gates:
        inc = inc * _per_step(gates["tls_diffusion"], 3)
    walk = np.cumsum(inc, axis=0)
    walk = np.concatenate([np.zeros((1, n, s)), walk], axis=0)
    # Telegraphic jumps: Poisson counts, state = parity, fixed offset per TLS.
    rates = np.exp(
        rng.uniform(np.log(p.jump_rate_hz[0]), np.log(p.jump_rate_hz[1]), (n, s))
    )
    offset = rng.uniform(-p.jump_max_mhz, p.jump_max_mhz, (n, s)) * 1e-3
    lam_jump = rates * 3600.0 * scale * dt
    counts = rng.poisson(lam_jump, size=(hrs, n, s))
    if "tls_jumps" in gates:
        counts = _gate_counts(
            counts, gates["tls_jumps"], lam_jump, grng, allow_more=True
        )
    parity = np.concatenate(
        [np.zeros((1, n, s), dtype=int), np.cumsum(counts, axis=0) % 2], axis=0
    )
    tls_f = base.tls_f[None] + walk + parity * offset[None]
    active = np.arange(hrs + 1)[:, None, None] >= arrival_hour[None]
    # Background T1 random walk (frozen when there is no drift), or with t1_ou_tau_hours > 0 an
    # Ornstein-Uhlenbeck walk on the same draws (stationary std t1_ou_sigma times rate_scale).
    z = rng.standard_normal((hrs, n))
    if p.t1_ou_tau_hours > 0:
        a = np.exp(-dt / p.t1_ou_tau_hours)
        log_t1 = _ou(z, a, p.t1_ou_sigma * scale, gates.get("t1_walk"))
    else:
        step = p.t1_sigma_per_day * np.sqrt(dt / 24.0) if scale > 0 else 0.0
        inc = z * step
        if "t1_walk" in gates:
            inc = inc * _per_step(gates["t1_walk"], 2)
        log_t1 = np.concatenate([np.zeros((1, n)), np.cumsum(inc, axis=0)])
    # A legacy mechanism that is off keeps its draws (the stream order) and loses its effect.
    if not p.on("tls_diffusion") or not p.on("tls_jumps"):
        moved = walk if p.on("tls_diffusion") else 0.0
        if not p.on("tls_jumps"):
            counts = np.zeros_like(counts)
            parity = np.zeros_like(parity)
        tls_f = base.tls_f[None] + moved + parity * offset[None]
    if not p.on("tls_arrivals"):
        arrival_hour[:, s0:] = NEVER
        active = np.arange(hrs + 1)[:, None, None] >= arrival_hour[None]
        arrivals = np.zeros_like(arrivals)
    if not p.on("t1_walk"):
        log_t1 = np.zeros_like(log_t1)
    new = _new_mechanisms(
        p, n, chip_seed=chip_seed, drift_seed=drift_seed, layout=layout, gates=gates
    )
    new.update(_ext_mechanisms(p, n, chip_seed=chip_seed, drift_seed=drift_seed, layout=layout))
    logger.debug(
        "trace chip_seed={} drift_seed={} scale={} qubits={} arrivals={}",
        chip_seed,
        drift_seed,
        scale,
        n,
        int(arrivals.sum()),
    )
    return DriftTrace(
        p,
        base,
        tls_f,
        active,
        np.exp(log_t1),
        counts,
        rates,
        arrival_hour,
        int(arrivals.sum()),
        **new,
    )


def growth_excess(p0: float, age_hours: np.ndarray, t_hours: np.ndarray) -> np.ndarray:
    """`cal_growth`: p0 x 10^(age / T) - p0, the error a gate has gained since its calibration
    `age_hours` ago; p0 x 10^(age / T) is capped at device.P_MAX (one channel's clip)."""
    expo = np.minimum(np.asarray(age_hours, float) / t_hours, np.log10(D.P_MAX / p0))
    return p0 * 10.0**expo - p0


def device_at(trace: DriftTrace, hour: int, cal: Calibration | None = None) -> D.Chip:
    """The device at step `hour` (0..steps; the hour itself at the default 60-minute step): a fresh
    copy, so consumers cannot disturb each other. `Calibration` hours are steps too.

    The legacy mechanisms change only t1ref, TLS centres and TLS presence. The new ones fill the
    optional Chip fields (left empty when off): `df` (frequency offset since the qubit's last
    calibration), `err_sq` / `err_cz` (control error since the gate's last calibration), `p_meas`,
    and `burst_frac` / `burst_t1` (the fraction of shots inside a burst and the T1 multiplier
    then). `cal` (default: everything calibrated at hour 0) matters only for the resettable ones."""
    if int(hour) != hour or not 0 <= hour <= trace.steps:
        raise ValueError(f"hour must be an integer step in 0..{trace.steps}, got {hour}")
    ch = trace.base.copy()
    ch.t1ref = ch.t1ref * trace.t1_factor[hour]
    ch.tls_f = trace.tls_f[hour].copy()
    ch.tls_a = np.where(trace.active[hour], ch.tls_a, 0.0)
    n = len(ch.fmax)
    if cal is None and trace.resettable:
        per_c = [a.shape[-1] for a in (trace.ctrl_cz, trace.growth_t_c, trace.group_c)
                 if a is not None]
        cal = Calibration.fresh(n, per_c[0] if per_c else 0)
    q = np.arange(n)
    if trace.global_t1 is not None:
        ch.t1ref = ch.t1ref * trace.global_t1[hour]
    if trace.kphi_factor is not None:
        ch.kphi = ch.kphi * trace.kphi_factor[hour]
    if trace.freq_walk is not None:
        ch.df = trace.freq_walk[hour] - trace.freq_walk[cal.qubit_hour, q]
    theta = phi = None
    if trace.ctrl_sq is not None:
        theta = trace.ctrl_sq[hour] - trace.ctrl_sq[cal.qubit_hour, q]
        c = np.arange(trace.ctrl_cz.shape[1])
        phi = trace.ctrl_cz[hour] - trace.ctrl_cz[cal.coupler_hour, c]
    if trace.common_sq is not None:
        gq, gc = trace.group_q, trace.group_c
        tq = trace.common_sq[hour, gq] - trace.common_sq[cal.qubit_hour, gq]
        tc = trace.common_cz[hour, gc] - trace.common_cz[cal.coupler_hour, gc]
        theta = tq if theta is None else theta + tq
        phi = tc if phi is None else phi + tc
    if theta is not None:
        ch.err_sq = np.sin(theta / 2.0) ** 2  # over-rotation by theta, Pauli twirled
        ch.err_cz = 0.75 * np.sin(phi / 2.0) ** 2  # CZ phase error phi, Pauli twirled
    if trace.growth_t_q is not None:
        p, dt_h = trace.params, trace.params.dt_hours
        age_q = (hour - cal.qubit_hour) * dt_h * p.rate_scale
        age_c = (hour - cal.coupler_hour) * dt_h * p.rate_scale
        add_q = growth_excess(p.growth_p0_sq, age_q, trace.growth_t_q)
        add_c = growth_excess(p.growth_p0_cz, age_c, trace.growth_t_c)
        ch.err_sq = add_q if not ch.err_sq.size else ch.err_sq + add_q
        ch.err_cz = add_c if not ch.err_cz.size else ch.err_cz + add_c
    if trace.p_meas is not None:
        ch.p_meas = trace.p_meas[hour].copy()
    if trace.sq_factor is not None:
        ch.sq_factor = trace.sq_factor[hour].copy()
    if trace.noisy is not None:
        p = trace.params
        base = ch.p_meas if ch.p_meas.size else np.full(n, D.P_MEAS)
        ch.p_meas = np.minimum(p.readout_max, np.where(trace.noisy, base * p.noisy_readout_factor,
                                                       base))
        sq = ch.sq_factor if ch.sq_factor.size else np.ones(n)
        ch.sq_factor = np.where(trace.noisy, sq * p.noisy_sq_factor, sq)
    for qk, start, end, factor in trace.kphi_events:  # dephasing excursions (`faults`)
        if start <= hour < end and cal.qubit_hour[qk] < start:
            ch.kphi[qk] = ch.kphi[qk] * factor
    if trace.burst_frac is not None:
        ch.burst_frac = np.array([trace.burst_frac[hour]])
        ch.burst_t1 = np.where(
            trace.burst_mask[hour], trace.params.burst_t1_factor, 1.0
        )
    return ch


# --- calibration of the arrival rate ------------------------------------------------------------


