"""Surface-code layout, synthetic transmon chips, Klimov-style physics, noisy Stim circuits, drift.

The chip model follows the error mechanisms of Klimov et al. 2024 (Nat. Commun. 15:2442):
relaxation with a background plus Lorentzian TLS defects, flux-noise dephasing proportional to the tuning-curve slope, stray
coupling (frequency collisions) between neighbours, and pulse distortion growing with the
CZ frequency excursion. Units: GHz, microseconds, 1/us.

Changes against the prototype: both memory bases (X and Z) are built, with the X basis
compiled to the same CZ + H form; gate counts used by the cost are the mean over the two bases.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import stim

T1Q_US = 0.025  # single-qubit gate length
TCZ_US = 0.034  # CZ gate length
TIDLE_US = 0.9  # data-qubit idle while ancillas are measured and reset
P_MEAS = 8e-3  # Willow SI Table S4: readout 0.8e-2
P_RESET = 1.5e-3  # Willow SI Table S4: reset 1.5e-3
ETA = 0.21  # |anharmonicity|, GHz; also the CZ pair detuning (|11>-|02> resonance)
STEP = 0.005  # frequency grid step, GHz
IDLE_BW = 0.55  # idle window below f_max, GHz
INT_BW = 0.65  # interaction window, GHz
DD_FACTOR = 0.25  # dynamical decoupling suppression of flux dephasing during idles
CHI_SQ_NN, W_SQ_NN = (
    3e-3,
    0.015,
)  # stray coupling, nearest neighbours (amplitude, half-width GHz)
CHI_SQ_NNN, W_SQ_NNN = 1e-3, 0.008  # next-nearest neighbours
CHI_CZ, W_CZ = 6e-3, 0.020  # CZ spectators
KAPPA_PD = 1e-3  # pulse distortion, error per GHz^2 of excursion
P_MAX = 0.3  # clip for any single channel
N_TLS = 4  # TLS slots per qubit (2-3 present at birth, the rest free for drift events)
BASES = ("x", "z")


@dataclass
class Layout:
    """Rotated surface-code memory patch (Stim's generator) in both bases, and its gate counts."""

    d: int
    rounds: int
    circuits: dict[str, stim.Circuit]
    qubits: list[int]
    loc: dict[int, int]
    xy: np.ndarray
    is_data: np.ndarray
    couplers: np.ndarray
    cmap: dict[tuple[int, int], int]
    cz_layer: np.ndarray
    nn: np.ndarray
    nnn: np.ndarray
    n1q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ncz: np.ndarray = field(default_factory=lambda: np.zeros(0))
    nidle: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def N(self) -> int:
        return len(self.qubits)

    @property
    def C(self) -> int:
        return len(self.couplers)


def _schedule(
    circ: stim.Circuit, loc: dict[int, int]
) -> tuple[set[int], dict[tuple[int, int], int], dict[int, int]]:
    ancillas: set[int] = set()
    cmap: dict[tuple[int, int], int] = {}
    layers: dict[int, int] = {}
    cx_in_round = 0
    for inst in circ:
        if inst.name == "MR":
            ancillas.update(loc[t.value] for t in inst.targets_copy())
            cx_in_round = 0
        elif inst.name == "CX":
            ts = [loc[t.value] for t in inst.targets_copy()]
            for a, b in zip(ts[::2], ts[1::2], strict=True):
                key = (min(a, b), max(a, b))
                if key not in cmap:
                    cmap[key] = len(cmap)
                    layers[cmap[key]] = cx_in_round
                elif layers[cmap[key]] != cx_in_round:
                    raise ValueError(f"coupler {key} appears in two layers")
            cx_in_round += 1
    return ancillas, cmap, layers


def build_layout(d: int) -> Layout:
    circs = {
        b: stim.Circuit.generated(
            f"surface_code:rotated_memory_{b}", distance=d, rounds=d
        ).flattened()
        for b in BASES
    }
    coords = circs["z"].get_final_qubit_coordinates()
    if coords != circs["x"].get_final_qubit_coordinates():
        raise ValueError("X and Z memory circuits use different qubit layouts")
    qubits = sorted(coords)
    loc = {q: i for i, q in enumerate(qubits)}
    xy = np.array([coords[q] for q in qubits], dtype=float)
    ancillas, cmap, layers = _schedule(circs["z"], loc)
    anc_x, cmap_x, layers_x = _schedule(circs["x"], loc)
    if (
        anc_x != ancillas
        or set(cmap_x) != set(cmap)
        or any(layers_x[cmap_x[k]] != layers[cmap[k]] for k in cmap)
    ):
        raise ValueError("X and Z memory circuits use different CX schedules")
    is_data = np.array([i not in ancillas for i in range(len(qubits))])
    couplers = np.array(sorted(cmap, key=lambda k: cmap[k]))
    cz_layer = np.array([layers[c] for c in range(len(cmap))])
    nn, nnn = [], []
    for i in range(len(qubits)):
        for j in range(i + 1, len(qubits)):
            dx, dy = np.abs(xy[i] - xy[j])
            if dx == 1 and dy == 1:
                nn.append((i, j))
            elif (dx, dy) in ((2, 0), (0, 2)):
                nnn.append((i, j))
    lay = Layout(
        d=d,
        rounds=d,
        circuits=circs,
        qubits=qubits,
        loc=loc,
        xy=xy,
        is_data=is_data,
        couplers=couplers,
        cmap=cmap,
        cz_layer=cz_layer,
        nn=np.array(nn),
        nnn=np.array(nnn),
    )
    counts = {"sq": np.zeros(lay.N), "cz": np.zeros(lay.C), "idle": np.zeros(lay.N)}
    for b in BASES:
        _, kinds = noisy_circuit(
            lay,
            b,
            np.zeros(lay.N),
            np.zeros(lay.C),
            np.zeros(lay.N),
            p_meas=0.0,
            p_reset=0.0,
        )
        for k in kinds:
            if k is not None and k[0] in counts:
                counts[k[0]][k[1]] += 1.0 / len(BASES)
    lay.n1q, lay.ncz, lay.nidle = counts["sq"], counts["cz"], counts["idle"]
    return lay


def noisy_circuit(
    lay: Layout,
    basis: str,
    p1q,
    pcz,
    pidle,
    *,
    p_meas: float = P_MEAS,
    p_reset: float = P_RESET,
):
    """Compile CX to CZ + H (adjacent H pairs cancel; RX = R then H, MX = H then M) with per-gate noise.

    Returns (circuit, kinds); kinds[i] = (kind, gate_index, local_qubits) for instruction i or None.

    The circuit is written as Stim program text and parsed once: one `Circuit.append` per noisy
    instruction cost most of a stream step. `repr` of a float round-trips exactly and the parser
    fuses equal neighbouring instructions as `append` does, so the circuit is identical (`==`) to
    the one the appends built.
    """
    lines: list[str] = []
    kinds: list = []
    pending: set[int] = set()
    loc, qid = lay.loc, lay.qubits

    def emit(name, targets, args=(), kind=None):
        a = f"({', '.join(repr(float(x)) for x in args)})" if len(args) else ""
        lines.append(f"{name}{a} {' '.join(str(int(t)) for t in targets)}")
        kinds.append(kind)

    def flush(qs):
        hq = sorted(q for q in qs if q in pending)
        if not hq:
            return
        emit("H", [qid[q] for q in hq])
        for q in hq:
            emit("DEPOLARIZE1", [qid[q]], [min(p1q[q], P_MAX)], ("sq", q, (q,)))
        pending.difference_update(hq)

    for inst in lay.circuits[basis]:
        name = inst.name
        tl = (
            [t.value for t in inst.targets_copy()]
            if name not in ("DETECTOR", "OBSERVABLE_INCLUDE")
            else []
        )
        if name == "H":
            pending.symmetric_difference_update({loc[t] for t in tl})
        elif name == "CX":
            pairs = [(loc[a], loc[b]) for a, b in zip(tl[::2], tl[1::2], strict=True)]
            pending.symmetric_difference_update({t for _, t in pairs})
            flush({q for pr in pairs for q in pr})
            emit("CZ", [qid[q] for pr in pairs for q in pr])
            for a, b in pairs:
                c = lay.cmap[(min(a, b), max(a, b))]
                emit(
                    "DEPOLARIZE2",
                    [qid[a], qid[b]],
                    [min(pcz[c], P_MAX)],
                    ("cz", c, (a, b)),
                )
            pending.symmetric_difference_update({t for _, t in pairs})
        elif name in ("MR", "M", "MX"):
            ql = [loc[t] for t in tl]
            if name == "MX":
                pending.symmetric_difference_update(set(ql))
            flush(set(ql))
            if name == "MR":
                for q in range(lay.N):
                    if lay.is_data[q]:
                        emit(
                            "DEPOLARIZE1",
                            [qid[q]],
                            [min(pidle[q], P_MAX)],
                            ("idle", q, (q,)),
                        )
            pm = np.asarray(p_meas, dtype=float)
            if pm.ndim == 0 or np.all(pm[ql] == pm[ql[0]]):
                p = float(pm) if pm.ndim == 0 else float(pm[ql[0]])
                emit("X_ERROR", tl, [p], ("meas", -1, tuple(ql)))
            else:  # per-qubit readout error (drift readout_drift)
                for t, q in zip(tl, ql, strict=True):
                    emit("X_ERROR", [t], [min(pm[q], P_MAX)], ("meas", -1, (q,)))
            emit("MR" if name == "MR" else "M", tl)
            if name == "MR":
                emit("X_ERROR", tl, [p_reset], ("reset", -1, tuple(ql)))
        elif name in ("R", "RX"):
            ql = [loc[t] for t in tl]
            emit("R", tl)
            emit("X_ERROR", tl, [p_reset], ("reset", -1, tuple(ql)))
            if name == "RX":
                pending.symmetric_difference_update(set(ql))
        else:
            lines.append(str(inst))
            kinds.append(None)
    if pending:
        raise RuntimeError(f"unflushed H on {pending}")
    return stim.Circuit("\n".join(lines)), kinds


@dataclass
class Chip:
    """Synthetic frequency-dependent device parameters (one row per qubit)."""

    fmax: np.ndarray
    t1ref: np.ndarray  # background T1 at 6.5 GHz, us
    tls_f: np.ndarray  # (N, N_TLS) centres, GHz
    tls_w: np.ndarray  # (N, N_TLS) half-widths, GHz
    tls_a: np.ndarray  # (N, N_TLS) peak extra relaxation rate, 1/us (0 = absent)
    kphi: np.ndarray  # dephasing rate per unit |df/dPhi|
    # Optional drift state (drift.device_at); an empty array means absent.
    df: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) GHz offset
    err_sq: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) 1Q control
    err_cz: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (C,) CZ control
    p_meas: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) readout
    burst_frac: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (1,) shots
    burst_t1: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) T1 factor
    sq_factor: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) 1Q error multiplier
    # (snake.Problem.gate_errors); empty, as everywhere before, means none
    gate_add: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def copy(self) -> Chip:
        return replace(
            self, **{k: getattr(self, k).copy() for k in self.__dataclass_fields__}
        )

    def in_burst(self) -> Chip | None:
        """The device during a burst (T1 times burst_t1, no burst fields), or None if the
        current batch has no burst shots."""
        if not self.burst_frac.size or self.burst_frac[0] <= 0:
            return None
        out = self.copy()
        out.t1ref = out.t1ref * out.burst_t1
        out.burst_frac, out.burst_t1 = np.zeros(0), np.zeros(0)
        return out


def sample_chip(n: int, rng: np.random.Generator) -> Chip:
    """Prototype distributions: f_max ~ N(6.7, 0.12) GHz, T1 ~ 75 us lognormal, 2-3 TLS per qubit."""
    fmax = rng.normal(6.7, 0.12, n)
    t1ref = 75.0 * np.exp(rng.normal(0.0, 0.2, n))
    ntls = rng.integers(2, 4, n)
    tls_f = fmax[:, None] - rng.uniform(0.0, 1.0, (n, N_TLS))
    tls_w = rng.uniform(0.002, 0.008, (n, N_TLS))
    tls_a = 1.0 / rng.uniform(3.0, 20.0, (n, N_TLS))
    tls_a[np.arange(N_TLS)[None, :] >= ntls[:, None]] = 0.0
    kphi = (1.0 / (60.0 * 4.6)) * np.exp(rng.normal(0.0, 0.3, n))
    return Chip(fmax, t1ref, tls_f, tls_w, tls_a, kphi)


def relax_rate(ch: Chip, q, f):
    """1/T1(f) in 1/us: Q-limited background plus Lorentzian TLS peaks."""
    q = np.asarray(q)
    f = np.asarray(f, dtype=float)
    r = (f / 6.5) / ch.t1ref[q]
    for k in range(ch.tls_f.shape[1]):
        w = ch.tls_w[q, k]
        r = r + ch.tls_a[q, k] * w**2 / ((f - ch.tls_f[q, k]) ** 2 + w**2)
    return r


def dfdphi(ch: Chip, q, f):
    """|df/dPhi| of a symmetric transmon, GHz per flux quantum."""
    f0 = ch.fmax[q] + ETA
    c = np.clip(((np.asarray(f) + ETA) / f0) ** 2, 1e-6, 1.0)
    return np.pi * f0 * np.sqrt(1.0 - c**2) / (2.0 * np.sqrt(c))


def coherence_err(ch: Chip, q, f, t_us: float, dd: float = 1.0, *, shift=None):
    """Pauli error from relaxation and flux dephasing over t_us at commanded frequency f.

    `shift` (GHz) moves the qubit's true frequency off the commanded one (drift freq_drift): its
    tuning curve shifts with it, so relaxation is read at f + shift and the dephasing slope at f."""
    fr = f if shift is None else np.asarray(f, dtype=float) + shift
    return t_us * (
        relax_rate(ch, q, fr) / 2.0 + dd * ch.kphi[q] * dfdphi(ch, q, f) / 2.0
    )


