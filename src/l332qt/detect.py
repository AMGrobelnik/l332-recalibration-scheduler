"""Syndrome-only detection of degraded qubits: rank qubits by how much their gate errors rose since
the last calibration, from the detection events a running memory experiment already produces.

Why. Healing and full Snake must pause the device to re-characterise every qubit; this module
reads only the detection events of QEC rounds the device runs anyway, plus the circuit (gate
layout and the noise model the decoder was given at the last calibration). It never sees a
qubit's true error.

Model (first order, stated as assumptions):

* A1. Every fault mechanism is an independent Bernoulli event. For detector j, with
  y_j = -1/2 ln(1 - 2 r_j) (r_j its detection rate), y_j = sum over mechanisms m flipping j of
  -1/2 ln(1 - 2 p_m), so y is exactly additive and approximately sum_m p_m. Differences
  dy = y_now - y_ref cancel the fixed readout and reset faults and every mechanism that did not
  change.
* A2. Drift changes only gate noise (the DEPOLARIZE1 and DEPOLARIZE2 channels: single-qubit,
  idle and CZ errors); readout and reset (X_ERROR) are fixed. This matches `drift.py`, where only
  the T1 landscape moves.
* A3. When qubit q degrades, every gate fault on q rises in proportion to its probability in
  the calibration circuit (a CZ fault is shared half and half between its two qubits). The
  unknown per qubit, x_q, is then the rise in expected gate faults per experiment touching q,
  the same quantity as `Problem.qubit_phys_error`, and dy = A^T x with
  A[q, j] = expected flips of detector j per gate fault on q, built from Stim's
  `explain_detector_error_model_errors` on the calibration circuit.
* A4. Pairwise statistics: for detectors i, j the edge probability
  p_ij = 1/2 - 1/2 sqrt(1 - 4 (<x_i x_j> - <x_i><x_j>) / (1 - 2<x_i> - 2<x_j> + 4<x_i x_j>))
  is exact when only independent mechanisms flipping both i and j correlate them (the estimator
  of Google's 2021 repetition-code paper, Chen et al., Nature 595:383, arXiv 2102.06132,
  <https://arxiv.org/abs/2102.06132>, also used in their 2023 surface-code paper; the paper is
  checked to exist and to introduce a correlation analysis, the formula itself is from memory,
  and `tests/test_detect.py` checks it on synthetic data). To first order, p_ij sums the
  probabilities of every mechanism whose symptom contains both i and j, so
  dp_ij = B^T x with B[q, ij] = expected co-flips of (i, j) per gate fault on q. Hyperedge
  mechanisms (four detectors) enter all six of their pairs, consistently in model and data.
* A5. Rate and pair estimates are treated as independent with delta-method variances
  (binomial counts); their real correlation is ignored in the weights.

Estimators (`method`):

* "filter": the plain estimator. Per qubit, a one-regressor weighted least-squares fit of dy
  on that qubit's row of A: the variance-weighted excess detection rate of the detectors the
  qubit takes part in, clipped at 0. It ignores that neighbouring qubits share detectors, so a
  degraded qubit also lifts its neighbours.
* "rates": joint non-negative least squares (NNLS) of dy on A^T x, weighted by 1/sigma.
  Deconvolves the shared detectors using the spatio-temporal pattern of each qubit's faults
  (a measurement-side fault flips a time-like pair, a data fault a space-like pair).
* "pairs": NNLS on the rate equations and the pair equations stacked. Pair estimates localise a
  mechanism to its two detectors and have smaller relative noise than rates, so this is the
  best-posed problem of the three.

Recommended default: "pairs". In `detect_validate` (10 chips per distance, drift rate_scale
1 and 3, hours 6, 24 and 72, no retuning, X and Z memories scored jointly) it gave the highest
Spearman correlation with the true per-qubit rise at every shot level: pooled over rates and
hours, 0.44 / 0.65 / 0.68 at d = 3 and 0.61 / 0.72 / 0.76 at d = 5 for 20k / 100k / 200k shots
per basis, against 0.32 to 0.54 for "rates" and 0.35 to 0.45 for "filter"; its top-10% set
hit the true top 10% in 62% (d = 3) and 81% (d = 5) of picks at 200k shots, random 12% and 10%.
Several circuits (the X and Z memories) can be scored together by passing sequences; their
equations are stacked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import stim
from l332qt import device as D
from l332qt.snake import Problem
from loguru import logger
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("filter", "rates", "pairs")
DEFAULT_METHOD = "pairs"
GATE_CHANNELS = {"DEPOLARIZE1": 3, "DEPOLARIZE2": 15}  # Pauli components per channel
_CHUNK = 50_000  # shots per float32 product (exact below 2**24 counts)
_SINKS: set[Path] = set()


def setup_logging(path: Path | None = None) -> None:
    """Add the file sink once."""
    target = path or ROOT / "results" / "logs" / "detect.log"
    if target in _SINKS:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.add(target, level="INFO", rotation="5 MB")
    _SINKS.add(target)


# --- statistics of one batch -----------------------------------------------------------------


@dataclass(frozen=True)
class DetectorStats:
    """Sufficient statistics of one batch: shot count, per-detector counts, co-occurrences."""

    shots: int
    ones: np.ndarray  # (D,) detection events per detector
    both: np.ndarray  # (D, D) shots in which both detectors fired (diagonal = ones)

    @property
    def n_det(self) -> int:
        return int(self.ones.shape[0])

    @property
    def rate(self) -> np.ndarray:
        return self.ones / self.shots

    @property
    def second(self) -> np.ndarray:
        return self.both / self.shots

    def __add__(self, other: DetectorStats) -> DetectorStats:
        """Pool two batches of the same circuit."""
        if other.n_det != self.n_det:
            raise ValueError(f"cannot pool {self.n_det} and {other.n_det} detectors")
        return DetectorStats(
            self.shots + other.shots, self.ones + other.ones, self.both + other.both
        )


def summarise(det_events: np.ndarray) -> DetectorStats:
    """Compress one batch of detection events (shots x detectors, bool or 0/1 integers)."""
    x = np.asarray(det_events)
    if x.ndim != 2:
        raise ValueError(
            f"detection events must be 2-D (shots, detectors), got {x.shape}"
        )
    if x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"need at least one shot and one detector, got {x.shape}")
    if x.dtype != bool and (
        not np.issubdtype(x.dtype, np.integer) or not np.isin(x, (0, 1)).all()
    ):
        raise ValueError("detection events must be bool or integers in {0, 1}")
    n, d = x.shape
    ones = np.zeros(d, np.int64)
    both = np.zeros((d, d), np.int64)
    for s in range(0, n, _CHUNK):
        blk = x[s : s + _CHUNK].astype(np.float32)
        ones += np.rint(blk.sum(axis=0)).astype(np.int64)
        both += np.rint(blk.T @ blk).astype(np.int64)
    return DetectorStats(int(n), ones, both)


# --- detector structure of a circuit -----------------------------------------------------------


@dataclass(frozen=True)
class DetectorMap:
    """How gate faults on each qubit show up in detectors (assumption A3)."""

    qubits: tuple[
        int, ...
    ]  # Stim qubit id of each local index (sorted, as device.Layout)
    A: np.ndarray  # (N, D) expected flips of detector j per gate fault on q
    pair_i: np.ndarray  # (P,) detector pairs co-flipped by some gate fault
    pair_j: np.ndarray
    B: np.ndarray  # (N, P) expected co-flips of each pair per gate fault on q

    @property
    def N(self) -> int:
        return len(self.qubits)

    @property
    def n_det(self) -> int:
        return int(self.A.shape[1])


def circuit_qubits(circuit: stim.Circuit) -> tuple[int, ...]:
    """Local qubit order: sorted Stim ids with coordinates (device.build_layout's order)."""
    coords = circuit.get_final_qubit_coordinates()
    return tuple(sorted(coords)) if coords else tuple(range(circuit.num_qubits))


def _fault_mass(circuit: stim.Circuit, loc: dict[int, int]) -> np.ndarray:
    """Per qubit, the total gate-fault probability per experiment (CZ shared half and half)."""
    mass = np.zeros(len(loc))
    for inst in circuit.flattened():
        if inst.name not in GATE_CHANNELS:
            continue
        p = inst.gate_args_copy()[0]
        ts = [loc[t.value] for t in inst.targets_copy()]
        width = 2 if inst.name == "DEPOLARIZE2" else 1
        for k in range(0, len(ts), width):
            for q in ts[k : k + width]:
                mass[q] += p / width
    return mass


@lru_cache(maxsize=32)
def _map_from_text(text: str) -> DetectorMap:
    circuit = stim.Circuit(text)
    qubits = circuit_qubits(circuit)
    loc = {q: i for i, q in enumerate(qubits)}
    n, nd = len(qubits), circuit.num_detectors
    A = np.zeros((n, nd))
    pairs: dict[tuple[int, int], np.ndarray] = {}
    expl = circuit.explain_detector_error_model_errors(
        reduce_to_one_representative_error=False
    )
    for ex in expl:
        dets = sorted(
            int(t.dem_target.val)
            for t in ex.dem_error_terms
            if t.dem_target.is_relative_detector_id()
        )
        if not dets:
            continue
        for cl in ex.circuit_error_locations:
            it = cl.instruction_targets
            if it.gate not in GATE_CHANNELS:
                continue
            qs = [loc[t.gate_target.value] for t in it.targets_in_range]
            w = it.args[0] / GATE_CHANNELS[it.gate] / len(qs)
            for q in qs:
                A[q, dets] += w
                for a in range(len(dets)):
                    for b in range(a + 1, len(dets)):
                        key = (dets[a], dets[b])
                        if key not in pairs:
                            pairs[key] = np.zeros(n)
                        pairs[key][q] += w
    mass = _fault_mass(circuit, loc)
    acting = mass > 0
    if not acting.any():
        raise ValueError("circuit has no gate noise (DEPOLARIZE1/2) to map to qubits")
    A[acting] /= mass[acting, None]
    keys = sorted(pairs)
    B = np.stack([pairs[k] for k in keys], axis=1) if keys else np.zeros((n, 0))
    B[acting] /= mass[acting, None]
    pi = np.array([k[0] for k in keys], dtype=int)
    pj = np.array([k[1] for k in keys], dtype=int)
    return DetectorMap(qubits, A, pi, pj, B)


def detector_map(circuit: stim.Circuit) -> DetectorMap:
    """Detector structure of a noisy circuit; cached on the circuit text."""
    return _map_from_text(str(circuit))


# --- estimates from statistics ------------------------------------------------------------------


def rate_features(st: DetectorStats) -> tuple[np.ndarray, np.ndarray]:
    """(y, var y) per detector, y = -1/2 ln(1 - 2r) (assumption A1)."""
    n = st.shots
    r = np.clip(st.rate, 0.0, 0.5 - 1.0 / (4 * n))
    y = -0.5 * np.log1p(-2.0 * r)
    var = np.maximum(r * (1 - r), 1.0 / n) / n / (1 - 2 * r) ** 2
    return y, var


def edge_probabilities(
    st: DetectorStats, i: np.ndarray, j: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(p_ij, var p_ij) for detector pairs (i, j), the pairwise estimator of assumption A4."""
    n = st.shots
    m, s = st.rate, st.second
    mi, mj, sij = m[i], m[j], s[i, j]
    cov = sij - mi * mj
    den = np.maximum(1 - 2 * mi - 2 * mj + 4 * sij, 1e-12)
    arg = np.clip(1 - 4 * cov / den, 1e-12, None)
    p = 0.5 - 0.5 * np.sqrt(arg)
    var_cov = (np.maximum(mi * (1 - mi) * mj * (1 - mj), 1.0 / n**2) + cov**2) / n
    var = var_cov / (den**2 * arg)
    return p, var


def _check(dm: DetectorMap, st: DetectorStats, name: str) -> None:
    if not isinstance(st, DetectorStats):
        raise TypeError(f"{name} must be DetectorStats, got {type(st).__name__}")
    if st.n_det != dm.n_det:
        raise ValueError(f"{name} has {st.n_det} detectors, the circuit has {dm.n_det}")


def _n_qubits(chip: D.Chip | D.Layout | Problem) -> int:
    if isinstance(chip, D.Chip):
        return len(chip.fmax)
    if isinstance(chip, D.Layout | Problem):
        return int(chip.N)
    raise TypeError(
        f"chip must be a Chip, Layout or Problem, got {type(chip).__name__}"
    )


def _system(
    dm: DetectorMap, now: DetectorStats, ref: DetectorStats, *, pairs: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted design (rows, N) and data (rows,) of one circuit."""
    y1, v1 = rate_features(now)
    y0, v0 = rate_features(ref)
    sig = np.sqrt(v1 + v0)
    rows, data = [dm.A.T / sig[:, None]], [(y1 - y0) / sig]
    if pairs and len(dm.pair_i):
        p1, w1 = edge_probabilities(now, dm.pair_i, dm.pair_j)
        p0, w0 = edge_probabilities(ref, dm.pair_i, dm.pair_j)
        sp = np.sqrt(w1 + w0)
        rows.append(dm.B.T / sp[:, None])
        data.append((p1 - p0) / sp)
    return np.vstack(rows), np.concatenate(data)


def _as_list(x, kind: type) -> list:
    return [x] if isinstance(x, kind) else list(x)


@logger.catch(reraise=True)
def score_qubits(
    *,
    circuit: stim.Circuit | Sequence[stim.Circuit],
    chip: D.Chip | D.Layout | Problem,
    now: DetectorStats | Sequence[DetectorStats],
    ref: DetectorStats | Sequence[DetectorStats],
    method: str = DEFAULT_METHOD,
) -> np.ndarray:
    """One non-negative score per qubit of `chip`: the estimated rise, since the batch `ref`, in
    expected gate faults per experiment touching the qubit (higher = more likely degraded).

    `circuit` is the noisy circuit at the last calibration (structure plus the noise model the
    decoder already uses); `now` and `ref` summarise batches of that circuit's detectors. Pass
    sequences (one entry per memory basis) to score several circuits jointly.
    """
    setup_logging()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    circs = _as_list(circuit, stim.Circuit)
    nows, refs = _as_list(now, DetectorStats), _as_list(ref, DetectorStats)
    if not circs or not len(circs) == len(nows) == len(refs):
        raise ValueError(
            f"need one now and one ref per circuit, got {len(circs)}, {len(nows)}, {len(refs)}"
        )
    n = _n_qubits(chip)
    maps = [detector_map(c) for c in circs]
    for dm, a, b in zip(maps, nows, refs, strict=True):
        if dm.N != n:
            raise ValueError(f"circuit has {dm.N} qubits, chip has {n}")
        _check(dm, a, "now")
        _check(dm, b, "ref")
    if method == "filter":
        num, den = np.zeros(n), np.zeros(n)
        for dm, a, b in zip(maps, nows, refs, strict=True):
            X, z = _system(dm, a, b, pairs=False)
            num += X.T @ z
            den += (X**2).sum(axis=0)
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        return np.maximum(out, 0.0)
    parts = [
        _system(dm, a, b, pairs=method == "pairs")
        for dm, a, b in zip(maps, nows, refs, strict=True)
    ]
    X = np.vstack([p[0] for p in parts])
    z = np.concatenate([p[1] for p in parts])
    if not np.any(z):
        return np.zeros(n)
    col = np.linalg.norm(X, axis=0)
    used = col > 0
    out = np.zeros(n)
    try:
        sol, _ = nnls(X[:, used] / col[used], z, maxiter=50 * n)
    except RuntimeError as err:
        raise RuntimeError(f"NNLS did not converge for {method}: {err}") from err
    out[used] = sol / col[used]
    return out
